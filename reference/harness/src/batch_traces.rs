//! Scripted `Batcher` scenarios: the scheduler-side differential fixtures.
//!
//! The real `infire_server::batcher::Batcher` is driven through its public
//! `forward` with a scripted executor that implements the public
//! `infire::ModelExecutor` contract like the reference's own test double: a
//! depth-sized FIFO of delayed results, optional PP1 pre-retirement and strict
//! validation of the explicit continuation side channel. Slots and pages come
//! from the real `infire::KVPageManager`.
//!
//! Every executor call, every submitted batch row and every emitted token is
//! recorded, so the C++ scheduler can be replayed against the same script and
//! compared call for call.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::time::Duration;

use infire::{
    BatchInstruction, ContinuationState, InfireError, KVCachePage, KVCacheSlot, KVPageManager,
    ModelExecutor, TOKENS_PER_PAGE,
};
use infire_server::batcher::Batcher;
use infire_server::service::InfireTask;
use tokio::sync::mpsc::{Sender, UnboundedReceiver, unbounded_channel};

use crate::json::J;
use crate::util::HarnessError;
use crate::{Context, Result, arr, bail, ensure, obj};

const INDEX_PATH: &str = "batch_traces/index.json";

/// The token every EOS rule makes the executor sample; `is_eos` accepts only it.
const EOS_TOKEN: u32 = 42;

#[derive(Clone)]
struct ExecutorConfig {
    pipeline_depth: usize,
    pre_retirement_supported: bool,
    explicit_continuation_state: bool,
    max_slots: usize,
    page_cnt: usize,
    page_alignment: usize,
    max_batch_sz: usize,
    max_task_tokens: usize,
    max_task_pages: usize,
    /// `(cache slot, position)` rows that sample the EOS token.
    eos_rules: Vec<(u16, u32)>,
    fixed_sample_token: Option<u32>,
}

impl ExecutorConfig {
    /// The reference mock's defaults for a pipeline depth.
    fn depth(pipeline_depth: usize) -> Self {
        Self {
            pipeline_depth,
            pre_retirement_supported: pipeline_depth == 1,
            explicit_continuation_state: pipeline_depth > 1,
            max_slots: 16,
            page_cnt: 1024,
            page_alignment: 1,
            max_batch_sz: TOKENS_PER_PAGE,
            max_task_tokens: 1024 * TOKENS_PER_PAGE,
            max_task_pages: 1024,
            eos_rules: Vec::new(),
            fixed_sample_token: None,
        }
    }

    fn with(mut self, set: impl FnOnce(&mut Self)) -> Self {
        set(&mut self);
        self
    }

    fn json(&self) -> J {
        obj! {
            "pipeline_depth" => self.pipeline_depth,
            "pre_retirement_supported" => self.pre_retirement_supported,
            "explicit_continuation_state" => self.explicit_continuation_state,
            "max_slots" => self.max_slots,
            "page_cnt" => self.page_cnt,
            "page_alignment" => self.page_alignment,
            "max_batch_sz" => self.max_batch_sz,
            "max_task_tokens" => self.max_task_tokens,
            "max_task_pages" => self.max_task_pages,
            "eos_token" => EOS_TOKEN,
            "eos_rules" => self
                .eos_rules
                .iter()
                .map(|(slot, position)| vec![*slot as usize, *position as usize])
                .collect::<Vec<Vec<usize>>>(),
            "fixed_sample_token" => self.fixed_sample_token,
        }
    }
}

/// Submissions kept for Continue-row lineage; a task is scheduled at least
/// every other visit of its pipe, so a handful of pipes' worth is plenty.
const ROW_TASK_HISTORY: u32 = 64;

/// The result of one submission, retired `pipeline_depth` calls later.
struct DelayedResult {
    outputs: Vec<Option<u32>>,
}

impl DelayedResult {
    fn sampled(&self) -> usize {
        self.outputs.len()
    }

    /// Copies the sampled rows into the batcher's output buffer.
    fn copy_into(&self, dst: &mut [u32]) {
        assert!(self.sampled() <= dst.len());
        for (row, token) in self.outputs.iter().enumerate() {
            if let Some(token) = token {
                dst[row] = *token;
            }
        }
    }

    fn outputs_json(&self) -> J {
        J::Arr(
            self.outputs
                .iter()
                .map(|token| token.map(J::from).unwrap_or(J::Null))
                .collect(),
        )
    }
}

/// Executor calls of the current `forward`, in order. Each call is a compact
/// array whose first element is the method name.
#[derive(Default)]
struct Trace {
    calls: Vec<J>,
    pending_results: usize,
    /// Free pages after the last executor call, straight from the harness's
    /// own page manager, so page use is exact even between two
    /// `availabe_pages` queries.
    pages_available: usize,
    /// Lowest free-page count after any call of the current forward. Pages
    /// are only reserved inside executor calls, so this is the forward's peak.
    min_pages_available: usize,
}

struct ScriptedExecutor {
    pages: KVPageManager,
    config: ExecutorConfig,
    trace: Rc<RefCell<Trace>>,
    pending_results: VecDeque<DelayedResult>,
    /// Number of submissions so far; the reference mock encodes it in the token.
    generation: u32,
    pp1_pre_retired: bool,
    pending_continuation_states: Option<Vec<ContinuationState>>,
    /// Cache slot of the task sampled at each row, keyed by submission.
    row_tasks: BTreeMap<u32, Vec<Option<u16>>>,
}

impl ScriptedExecutor {
    fn new(config: ExecutorConfig, trace: Rc<RefCell<Trace>>) -> Result<Self> {
        let depth = config.pipeline_depth;
        ensure!(depth > 0, "pipeline depth must be positive");
        ensure!(
            !config.pre_retirement_supported || depth == 1,
            "pre-retirement is a PP1 capability"
        );
        let this = Self {
            pages: KVPageManager::new(config.max_slots, config.page_cnt),
            config,
            trace,
            pending_results: VecDeque::from_iter(
                (0..depth).map(|_| DelayedResult { outputs: Vec::new() })
            ),
            generation: 0,
            pp1_pre_retired: false,
            pending_continuation_states: None,
            row_tasks: BTreeMap::new(),
        };
        Ok(this)
    }

    fn log(&self, call: J) {
        let mut trace = self.trace.borrow_mut();
        trace.calls.push(call);
        trace.pages_available = self.pages.pages_avalable();
        trace.min_pages_available = trace.min_pages_available.min(trace.pages_available);
    }

    /// The token sampled for row `row`, and the cache slot of its task.
    fn token_for(&self, submission: u32, row: usize, batch: &[BatchInstruction]) -> (u32, Option<u16>) {
        let (task, position) = match &batch[row] {
            BatchInstruction::Token { cache_slot, position, .. } => (Some(*cache_slot), *position),
            // A Continue row names the row its task had in its pipe's
            // previous batch. A pipe is scheduled every `pipeline_depth`
            // submissions and skips a visit while its sample is pending, so
            // walk back through that pipe's submissions.
            BatchInstruction::Continue { slot, position, .. } => {
                let depth = self.config.pipeline_depth as u32;
                let task = (1..=submission / depth).find_map(|back| {
                    self.row_tasks
                        .get(&(submission - back * depth))
                        .and_then(|rows| rows.get(*slot as usize).copied().flatten())
                });
                (task, *position)
            }
        };
        let rule_hits = task.is_some_and(|slot| self.config.eos_rules.contains(&(slot, position)));
        let token = match self.config.fixed_sample_token {
            Some(fixed) => fixed,
            None if rule_hits => EOS_TOKEN,
            None => 1_000_000 + self.generation * 10_000 + row as u32,
        };
        (token, task)
    }
}

impl ModelExecutor for ScriptedExecutor {
    fn supports_explicit_continuation_state(&self) -> bool {
        let supported = self.config.explicit_continuation_state;
        self.log(arr!["supports_explicit_continuation_state", supported]);
        supported
    }

    fn set_continuation_state(&mut self, states: &[ContinuationState]) -> infire::Result<()> {
        self.log(J::Arr(
            std::iter::once(J::str("set_continuation_state"))
                .chain(states.iter().map(state_json))
                .collect(),
        ));
        if self.pending_continuation_states.is_some() {
            return Err(InfireError::InvalidExecutionConfig(
                "stale scripted continuation state".to_string(),
            ));
        }
        self.pending_continuation_states = Some(states.to_vec());
        Ok(())
    }

    fn retire_pending_result(&mut self, dst: &mut [u32]) -> infire::Result<Option<usize>> {
        if !self.config.pre_retirement_supported {
            self.log(arr!["retire_pending_result", J::Null]);
            return Ok(None);
        }
        assert_eq!(self.config.pipeline_depth, 1);
        if self.pp1_pre_retired {
            // The previous forward pre-retired and then failed before
            // submitting. The reference CUDA executor rejects the hook in
            // this state; the scripted executor reports the same error.
            self.log(arr!["retire_pending_result", "error"]);
            return Err(InfireError::InvalidExecutionConfig(
                "retire_pending_result requires one pending PP1 submission".to_string(),
            ));
        }
        assert_eq!(self.pending_results.len(), 1);
        let retiring = self.pending_results.pop_front().unwrap();
        self.trace.borrow_mut().pending_results -= 1;
        retiring.copy_into(dst);
        self.pp1_pre_retired = true;
        self.log(arr![
            "retire_pending_result",
            retiring.sampled(),
            retiring.outputs_json()
        ]);
        Ok(Some(retiring.sampled()))
    }

    fn do_forward(
        &mut self,
        new_batch: &[BatchInstruction],
        prev_result: &mut [u32],
    ) -> infire::Result<usize> {
        let continuation_states = self.pending_continuation_states.take();
        if self.config.explicit_continuation_state {
            let continue_count = new_batch
                .iter()
                .filter(|instruction| matches!(instruction, BatchInstruction::Continue { .. }))
                .count();
            if continue_count > 0 && continuation_states.is_none() {
                return Err(InfireError::InvalidExecutionConfig(
                    "scripted executor missing continuation side channel".to_string(),
                ));
            }
            let states = continuation_states.as_deref().unwrap_or_default();
            if states.len() != continue_count {
                return Err(InfireError::InvalidExecutionConfig(
                    "scripted executor continuation state count mismatch".to_string(),
                ));
            }
            for (index, state) in states.iter().enumerate() {
                if state.submitted_batch_row >= new_batch.len()
                    || states[..index]
                        .iter()
                        .any(|previous| previous.submitted_batch_row == state.submitted_batch_row)
                {
                    return Err(InfireError::InvalidExecutionConfig(
                        "scripted executor invalid continuation state row".to_string(),
                    ));
                }
                match &new_batch[state.submitted_batch_row] {
                    BatchInstruction::Continue { position, .. } if *position == state.position => {}
                    _ => {
                        return Err(InfireError::InvalidExecutionConfig(
                            "scripted executor misaligned continuation state".to_string(),
                        ));
                    }
                }
            }
        }

        let mut outputs = Vec::new();
        let mut sampled = Vec::new();
        let mut row_tasks: Vec<Option<u16>> = vec![None; new_batch.len()];
        for (row, instruction) in new_batch.iter().enumerate() {
            let sampled_row = matches!(
                instruction,
                BatchInstruction::Token { prefill: false, .. } | BatchInstruction::Continue { .. }
            );
            if sampled_row {
                outputs.resize(row + 1, None);
                let (token, task) = self.token_for(self.generation, row, new_batch);
                outputs[row] = Some(token);
                row_tasks[row] = task;
                sampled.push(J::Arr(vec![row.into(), token.into(), task.into()]));
            }
        }
        let submitted = self.generation;
        self.row_tasks.retain(|key, _| key + ROW_TASK_HISTORY > submitted);
        self.row_tasks.insert(submitted, row_tasks);
        self.pending_results.push_back(DelayedResult { outputs });
        self.trace.borrow_mut().pending_results += 1;
        self.generation += 1;

        let (retiring, extent) = if self.pp1_pre_retired {
            // The pre-retirement hook already consumed the only result.
            assert_eq!(self.config.pipeline_depth, 1);
            assert_eq!(self.pending_results.len(), 1);
            self.pp1_pre_retired = false;
            (J::Null, 0)
        } else {
            let retiring = self
                .pending_results
                .pop_front()
                .expect("the pipeline always has a retiring generation");
            self.trace.borrow_mut().pending_results -= 1;
            retiring.copy_into(prev_result);
            (
                obj! {"sampled" => retiring.sampled(), "outputs" => retiring.outputs_json()},
                retiring.sampled(),
            )
        };
        self.log(obj! {
            "call" => "do_forward",
            "submission" => submitted,
            "continuation_states" => match continuation_states {
                Some(states) => J::Arr(states.iter().map(state_json).collect()),
                None => J::Null,
            },
            "batch" => new_batch.iter().map(row_json).collect::<Vec<J>>(),
            "sampled_rows" => sampled,
            "retiring" => retiring,
            "returned" => extent,
        });
        Ok(extent)
    }

    fn is_eos(&self, token: u32) -> bool {
        let eos = token == EOS_TOKEN;
        self.log(arr!["is_eos", token, eos]);
        eos
    }

    fn max_task_pages(&self) -> usize {
        self.log(arr!["max_task_pages", self.config.max_task_pages]);
        self.config.max_task_pages
    }

    fn max_task_tokens(&self) -> usize {
        self.log(arr!["max_task_tokens", self.config.max_task_tokens]);
        self.config.max_task_tokens
    }

    fn max_batch_sz(&self) -> usize {
        self.log(arr!["max_batch_sz", self.config.max_batch_sz]);
        self.config.max_batch_sz
    }

    fn pipeline_depth(&self) -> usize {
        self.log(arr!["pipeline_depth", self.config.pipeline_depth]);
        self.config.pipeline_depth
    }

    fn reserve_slot(&mut self) -> Option<KVCacheSlot> {
        let slot = self.pages.reserve_slot();
        self.log(arr!["reserve_slot", slot.as_ref().map(KVCacheSlot::slot)]);
        slot
    }

    fn reserve_page(&mut self, position: usize) -> Option<KVCachePage> {
        let page = self.pages.reserve_page_with_alignment(self.config.page_alignment);
        self.log(arr!["reserve_page", position, page.as_ref().map(KVCachePage::page)]);
        page
    }

    fn pages_required(&self, position: usize, remaining_prompt_len: usize) -> usize {
        let pages = remaining_prompt_len.div_ceil(TOKENS_PER_PAGE);
        self.log(arr!["pages_required", position, remaining_prompt_len, pages]);
        pages
    }

    fn availabe_pages(&self) -> usize {
        let available = self.pages.pages_avalable();
        self.log(arr!["availabe_pages", available]);
        available
    }

    fn total_pages(&self) -> usize {
        let total = self.pages.total_pages();
        self.log(arr!["total_pages", total]);
        total
    }
}

fn state_json(state: &ContinuationState) -> J {
    obj! {
        "submitted_batch_row" => state.submitted_batch_row,
        "latest_token" => state.latest_token,
        "position" => state.position,
        "cache_slot" => state.cache_slot,
        "temperature" => J::F32(state.temperature),
        "top_k" => state.top_k,
        "top_p" => J::F32(state.top_p),
        "presence_penalty" => J::F32(state.presence_penalty),
        "repetition_penalty" => J::F32(state.repetition_penalty),
        "frequency_penalty" => J::F32(state.frequency_penalty),
        "use_penalties" => state.use_penalties,
    }
}

fn row_json(row: &BatchInstruction) -> J {
    match row {
        BatchInstruction::Token {
            token,
            position,
            prefill,
            temperature,
            top_k,
            top_p,
            rand,
            cache_slot,
            cache_page,
            presence_penalty,
            repetition_penalty,
            frequency_penalty,
            penalty_tokens,
        } => obj! {
            "kind" => "token",
            "token" => *token,
            "position" => *position,
            "prefill" => *prefill,
            "temperature" => J::F32(*temperature),
            "top_k" => *top_k,
            "top_p" => J::F32(*top_p),
            "rand" => J::F32(*rand),
            "cache_slot" => *cache_slot,
            "cache_page" => *cache_page,
            "presence_penalty" => presence_penalty.map(J::F32),
            "repetition_penalty" => repetition_penalty.map(J::F32),
            "frequency_penalty" => frequency_penalty.map(J::F32),
            "penalty_tokens" => penalty_tokens.as_deref().map(|tokens| tokens.to_vec()),
        },
        BatchInstruction::Continue {
            slot,
            position,
            rand,
            cache_page,
            penalty_tokens,
        } => obj! {
            "kind" => "continue",
            "slot" => *slot,
            "position" => *position,
            "rand" => J::F32(*rand),
            "cache_page" => *cache_page,
            "penalty_tokens" => penalty_tokens.as_deref().map(|tokens| tokens.to_vec()),
        },
    }
}

/// One request admitted to the batcher.
#[derive(Clone)]
struct TaskSpec {
    name: &'static str,
    prompt: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    /// (presence, repetition, frequency)
    penalties: Option<(f32, f32, f32)>,
    seed: u64,
    ignore_eos: bool,
}

impl TaskSpec {
    fn new(name: &'static str, prompt_len: usize, max_tokens: usize) -> Self {
        Self {
            name,
            prompt: (0..prompt_len as u32).map(|i| 1000 + i).collect(),
            max_tokens,
            temperature: 0.0,
            top_k: u32::MAX,
            top_p: 1.0,
            penalties: None,
            seed: 0,
            ignore_eos: false,
        }
    }

    fn with(mut self, set: impl FnOnce(&mut Self)) -> Self {
        set(&mut self);
        self
    }

    fn build(&self) -> (InfireTask, UnboundedReceiver<u32>) {
        let (response_sender, response_receiver) = unbounded_channel();
        (
            InfireTask {
                prompt: self.prompt.clone(),
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
                presence_penalty: self.penalties.map(|p| p.0),
                repetition_penalty: self.penalties.map(|p| p.1),
                frequency_penalty: self.penalties.map(|p| p.2),
                seed: Some(self.seed),
                response_sender,
                max_tokens: self.max_tokens,
                ignore_eos: self.ignore_eos,
            },
            response_receiver,
        )
    }

    fn json(&self) -> J {
        obj! {
            "name" => self.name,
            "prompt_len" => self.prompt.len(),
            "prompt_first" => self.prompt.first().copied(),
            "max_tokens" => self.max_tokens,
            "temperature" => J::F32(self.temperature),
            "top_k" => self.top_k,
            "top_p" => J::F32(self.top_p),
            "presence_penalty" => self.penalties.map(|p| J::F32(p.0)),
            "repetition_penalty" => self.penalties.map(|p| J::F32(p.1)),
            "frequency_penalty" => self.penalties.map(|p| J::F32(p.2)),
            "seed" => self.seed,
            "ignore_eos" => self.ignore_eos,
        }
    }
}

/// One scripted action.
#[derive(Clone, Copy)]
enum Step {
    /// Admit a task with a non-blocking send.
    Send(&'static str),
    /// One `Batcher::forward`.
    Forward,
    /// Close a task's response channel (client disconnect).
    Disconnect(&'static str),
    /// Stop admitting: drop the admission sender.
    CloseAdmission,
    /// Forward until `forward` fails with `Sender disconnected`, i.e. until
    /// the batcher has dropped every task. The harness releases admission
    /// (drops the sender) at the moment every response channel is closed: a
    /// task's channel closes when the batcher drops it, and an idle batcher
    /// would otherwise wait for admissions forever.
    Drain,
}

/// Statistics every scenario asserts on, so a scenario cannot silently stop
/// exercising what its note claims.
#[derive(Clone, Default)]
struct Expect {
    forwards: Option<usize>,
    rows: Option<usize>,
    max_pages_used: Option<usize>,
    replays: Option<usize>,
    /// `(task, number of tokens received)`.
    tokens: Vec<(&'static str, usize)>,
    /// Tasks still waiting when the script ends (a stalled request).
    unreleased: Vec<&'static str>,
}

struct Scenario {
    name: &'static str,
    note: &'static str,
    executor: ExecutorConfig,
    separate_prefill_jobs: bool,
    kv_admission: bool,
    channel_capacity: usize,
    tasks: Vec<TaskSpec>,
    steps: Vec<Step>,
    expect: Expect,
}

#[derive(Default)]
struct Stats {
    forwards: usize,
    rows: usize,
    max_pages_used: usize,
    replays: usize,
    tokens: BTreeMap<&'static str, usize>,
    /// Tasks whose response channel is still open when the script ends.
    unreleased: Vec<&'static str>,
}

impl Stats {
    fn json(&self) -> J {
        obj! {
            "forwards" => self.forwards,
            "rows" => self.rows,
            "max_pages_used" => self.max_pages_used,
            "replays" => self.replays,
            "tokens" => J::Obj(
                self.tokens
                    .iter()
                    .map(|(name, count)| (name.to_string(), (*count).into()))
                    .collect(),
            ),
            "unreleased" => self.unreleased.clone(),
        }
    }
}

struct LiveTask {
    spec: TaskSpec,
    receiver: UnboundedReceiver<u32>,
    tokens: Vec<u32>,
    closed: bool,
}

/// Which `reserve_slot` call each cache slot's rows belong to. A task keeps
/// its slot while it waits for a replay, so a prefill that restarts at
/// position 0 without a new reservation of that slot is a replay.
#[derive(Default)]
struct SlotTracker {
    reservations: BTreeMap<u16, usize>,
    seen: BTreeMap<u16, usize>,
}

impl SlotTracker {
    fn reserved(&mut self, slot: u16) {
        *self.reservations.entry(slot).or_insert(0) += 1;
    }

    /// Whether a prefill row at position 0 for `slot` restarts a task that
    /// already prefilled under the same reservation.
    fn starts_replay(&self, slot: u16) -> bool {
        self.seen.get(&slot).is_some() && self.seen.get(&slot) == self.reservations.get(&slot)
    }

    fn seen(&mut self, slot: u16) {
        if let Some(epoch) = self.reservations.get(&slot) {
            self.seen.insert(slot, *epoch);
        }
    }
}

/// What the controller asks the batcher's thread to do.
enum Command {
    Forward,
}

enum Report {
    Constructed { calls: Vec<J> },
    Forwarded {
        error: Option<String>,
        calls: Vec<J>,
        pages_available: usize,
        /// Lowest free-page count after any call, or the final one when the
        /// forward made no call.
        min_pages_available: usize,
    },
    Failed(String),
}

/// `forward` blocks forever when the batcher runs out of tasks while the
/// admission channel is still open, so nothing may wait on it unconditionally.
/// An explicit `Forward` step that hits this is a script bug; two seconds is
/// far longer than any scripted forward needs.
const WATCHDOG: Duration = Duration::from_secs(2);

/// Poll interval while a Drain watches the response channels.
const POLL: Duration = Duration::from_millis(1);

/// Drives one scenario. The batcher lives on its own thread; the controller
/// owns the admission sender and every response receiver.
struct Runner<'a> {
    scenario: &'a Scenario,
    sender: Option<Sender<InfireTask>>,
    commands: std::sync::mpsc::Sender<Command>,
    reports: std::sync::mpsc::Receiver<Report>,
    live: Vec<LiveTask>,
    steps: Vec<J>,
    stats: Stats,
    slots: SlotTracker,
    step_index: usize,
    last_forward_error: Option<String>,
    /// Set during a Drain: release admission as soon as every task is released.
    releasing: bool,
    /// Admission was released while the current forward was running.
    released_in_step: bool,
}

pub fn generate(ctx: &mut Context) -> Result<()> {
    let scenarios = scenarios()?;
    ensure!(scenarios.len() >= 30, "at least 30 scenarios are required");
    let dump = std::env::var_os("INFIRE_HARNESS_DUMP_EXPECT").is_some();
    let mut index = Vec::new();
    let mut dumped = Vec::new();
    for scenario in &scenarios {
        if std::env::var_os("INFIRE_HARNESS_DEBUG_DIR").is_some() {
            eprintln!("scenario {}", scenario.name);
        }
        let (trace, stats, numbers) = Runner::start(scenario)?.run()?;
        let path = format!("batch_traces/{}.json", scenario.name);
        let steps = trace_steps(&trace);
        ctx.fixtures.add(&path, &trace)?;
        ctx.fixtures.note(&path, "steps", steps);
        ctx.fixtures.note(&path, "forwards", numbers.forwards);
        if dump {
            dumped.push(dump_expectation(scenario, &numbers));
        }
        index.push(obj! {
            "name" => scenario.name,
            "note" => scenario.note,
            "file" => path.as_str(),
            "steps" => steps,
            "stats" => stats.clone(),
        });
    }
    if !dumped.is_empty() {
        eprintln!(
            "// EXPECT BEGIN\nfn expectations() -> Vec<(&'static str, Expect)> {{\n    vec![\n{}\n    ]\n}}\n// EXPECT END",
            dumped.join("\n")
        );
    }
    let count = index.len();
    let fixture = obj! {
        "schema" => "infire.golden.batch_traces/1",
        "source" => "infire/infire-server/src/batcher.rs (Batcher::new, Batcher::forward), infire/infire/src/lib.rs (ModelExecutor), infire/infire/src/cache.rs (KVPageManager)",
        "provenance" => "public_api",
        "semantics" => obj! {
            "executor" => "The scripted executor reproduces the contract of the reference's MockExecutor: every public submission enters a FIFO of pipeline_depth results and do_forward returns the oldest. A sampled token is 1_000_000 + submission * 10_000 + row (submission counts do_forward calls from 0), or the EOS token 42 when an eos_rule matches the row's (cache slot, position); with fixed_sample_token every row samples that token. is_eos accepts only 42. Slots and pages come from the real KVPageManager with the given page alignment.",
            "scenario" => "executor: the scripted executor's settings. batcher: Batcher::new(executor, separate_prefill_jobs) with INFIRE_KV_ADMISSION=1 when kv_admission is set, and the capacity of the admission channel. INFIRE_DECODE_DIAGNOSTICS is unset. tasks: the requests, by name; prompt tokens are 1000.., seeds are fixed. steps: the script. construction_calls are the executor calls made by Batcher::new.",
            "steps" => "send: InfireTask into the admission channel with try_send (outcome queued, full or closed; a refused task never runs). forward: one Batcher::forward. disconnect: the task's response receiver is closed (client disconnect). close_admission: the admission sender is dropped. drain: forward until forward fails with Sender disconnected, i.e. until the batcher has dropped every task (it drops a finished one at its next visit, which releases its slot and pages). The harness releases admission the moment every response channel is closed and marks that step admission_released: an idle batcher waits for admissions forever while the channel is open.",
            "steps[].calls" => "Every ModelExecutor call during that forward, in order, as a compact array whose first element is the method name: [retire_pending_result, sampled extent | null, [output token | null per row]], [set_continuation_state, state...], [reserve_slot, slot | null], [reserve_page, position, page | null], [pages_required, position, remaining, result], [availabe_pages, n], [total_pages, n], [is_eos, token, result], [max_task_tokens, n] and the other capability queries. do_forward is an object: submission (do_forward count), continuation_states (null when the executor does not ask for them), batch (every row with all of its fields; rand is the sampling random number drawn from the task's ChaCha20Rng), sampled_rows [row, token, cache_slot], retiring (the result copied into the batcher's output buffer: the sampled extent and one token or null per row) and returned (the extent).",
            "steps[].batch_rows" => "Rows in the submitted batch. all_continue: the batch is non-empty and every row is a Continue row, the reference's CUDA graph eligibility rule. pages_available_low and pages_available_after are free pages of the harness page manager: the lowest seen after any executor call of the forward (pages are only reserved inside those calls, so this is the forward's peak use) and the count after the last call. queued_before: tasks waiting in the admission channel.",
            "steps[].tokens" => "Tokens the tasks received during that step, by task name; released lists the tasks whose response channel closed in that step (all tokens delivered, or the request was dropped).",
            "steps[].error" => "Batcher::forward returned an error. Sender disconnected: forward looked for admissions and found the channel closed and empty. The reference reports it whenever that happens, even with work in flight; after such a failure a PP1 executor is left pre-retired and rejects the next retire_pending_result (Invalid execution configuration), so admission must outlive the requests.",
            "stats" => "forwards (successful), rows submitted, max_pages_used, replays (a prefill restarting at position 0 for a slot that already prefilled under the same reservation, i.e. recompute after an eviction), tokens per task. The generator asserts the scenario's expectations against them; asserted lists the checks, final the tokens each task received.",
        },
        "scenarios" => index,
    };
    ctx.fixtures.add(INDEX_PATH, &fixture)?;
    ctx.fixtures.note(INDEX_PATH, "scenarios", count);
    Ok(())
}

fn trace_steps(trace: &J) -> usize {
    let J::Obj(pairs) = trace else {
        return 0;
    };
    match pairs.iter().find(|(key, _)| key == "steps") {
        Some((_, J::Arr(steps))) => steps.len(),
        _ => 0,
    }
}

fn dump_expectation(scenario: &Scenario, stats: &Stats) -> String {
    let number = |value: Option<usize>| value.map_or("None".to_string(), |value| format!("Some({value})"));
    let list = |items: &[&'static str]| {
        items
            .iter()
            .map(|item| format!("{item:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let tokens = stats
        .tokens
        .iter()
        .map(|(name, count)| format!("({name:?}, {count})"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "        ({:?}, Expect {{ forwards: {}, rows: {}, max_pages_used: {}, replays: {}, tokens: vec![{}], unreleased: vec![{}] }}),",
        scenario.name,
        number(Some(stats.forwards)),
        number(Some(stats.rows)),
        number(Some(stats.max_pages_used)),
        number(Some(stats.replays)),
        tokens,
        list(&stats.unreleased),
    )
}

fn field<'a>(pairs: &'a [(String, J)], key: &str) -> Option<&'a J> {
    pairs.iter().find(|(name, _)| name == key).map(|(_, value)| value)
}

impl<'a> Runner<'a> {
    fn start(scenario: &'a Scenario) -> Result<Self> {
        let (sender, receiver) = tokio::sync::mpsc::channel::<InfireTask>(scenario.channel_capacity);
        let (commands, command_queue) = std::sync::mpsc::channel::<Command>();
        let (reports, report_queue) = std::sync::mpsc::channel::<Report>();
        let config = scenario.executor.clone();
        let separate_prefill_jobs = scenario.separate_prefill_jobs;

        // `Batcher::new` reads both variables on the worker thread. They are
        // changed here, before that thread exists, and restored only once it
        // has reported its construction; this thread waits for that report
        // meanwhile, so no thread reads the environment while it changes.
        let previous_admission = std::env::var_os("INFIRE_KV_ADMISSION");
        let previous_diagnostics = std::env::var_os("INFIRE_DECODE_DIAGNOSTICS");
        // SAFETY: see above.
        unsafe {
            match scenario.kv_admission.then_some("1") {
                Some(value) => std::env::set_var("INFIRE_KV_ADMISSION", value),
                None => std::env::remove_var("INFIRE_KV_ADMISSION"),
            }
            std::env::remove_var("INFIRE_DECODE_DIAGNOSTICS");
        }
        let restore = |name: &str, previous: Option<std::ffi::OsString>| {
            // SAFETY: see above.
            unsafe {
                match previous {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        };
        std::thread::spawn(move || {
            let scenario = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let trace = Rc::new(RefCell::new(Trace::default()));
                let executor =
                    ScriptedExecutor::new(config, Rc::clone(&trace)).map_err(|err| err.to_string())?;
                let mut batcher = Batcher::new(Box::new(executor), separate_prefill_jobs);
                let mut receiver = receiver;
                // `Batcher::new` queries the executor's capabilities.
                let construction = std::mem::take(&mut trace.borrow_mut().calls);
                reports
                    .send(Report::Constructed { calls: construction })
                    .map_err(|_| "controller gone".to_string())?;
                for command in command_queue {
                    match command {
                        Command::Forward => {
                            {
                                let mut trace = trace.borrow_mut();
                                trace.calls.clear();
                                trace.min_pages_available = usize::MAX;
                            }
                            let outcome = batcher.forward(&mut receiver);
                            let (calls, pages_available, min_pages_available) = {
                                let mut trace = trace.borrow_mut();
                                let min = trace.min_pages_available;
                                (
                                    std::mem::take(&mut trace.calls),
                                    trace.pages_available,
                                    if min == usize::MAX { trace.pages_available } else { min },
                                )
                            };
                            reports
                                .send(Report::Forwarded {
                                    error: outcome.err().map(|err| err.to_string()),
                                    calls,
                                    pages_available,
                                    min_pages_available,
                                })
                                .map_err(|_| "controller gone".to_string())?;
                        }
                    }
                }
                Ok(())
            }));
            match scenario {
                Ok(Ok(())) => {}
                Ok(Err(message)) => {
                    let _ = reports.send(Report::Failed(message));
                }
                Err(panic) => {
                    let message = panic
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string());
                    let _ = reports.send(Report::Failed(format!("batcher thread panicked: {message}")));
                }
            }
        });
        let construction_calls = match report_queue.recv() {
            Ok(Report::Constructed { calls }) => calls,
            Ok(Report::Failed(message)) => return Err(HarnessError(message)),
            Ok(_) => return Err(HarnessError("unexpected report from the batcher thread".into())),
            Err(_) => return Err(HarnessError("batcher thread exited without reporting".into())),
        };
        restore("INFIRE_KV_ADMISSION", previous_admission);
        restore("INFIRE_DECODE_DIAGNOSTICS", previous_diagnostics);

        let mut runner = Self {
            scenario,
            sender: Some(sender),
            commands,
            reports: report_queue,
            live: Vec::new(),
            steps: Vec::new(),
            stats: Stats::default(),
            slots: SlotTracker::default(),
            step_index: 1,
            last_forward_error: None,
            releasing: false,
            released_in_step: false,
        };
        runner.steps.push(obj! {
            "step" => 0usize,
            "action" => "construct",
            "calls" => construction_calls,
        });
        // The thread ends when the runner drops the command sender.
        Ok(runner)
    }

    fn record_step(&mut self, record: J) {
        self.steps.push(record);
        self.step_index += 1;
    }

    /// One `Batcher::forward` on the batcher thread.
    fn forward(&mut self) -> Result<()> {
        self.released_in_step = false;
        let queued = self.receiver_len();
        self.commands
            .send(Command::Forward)
            .map_err(|_| HarnessError("batcher thread exited".to_string()))?;
        let report = loop {
            if self.releasing {
                // Channels are polled for closure only: tokens are read
                // after the forward reports, so each step record shows
                // exactly the tokens its forward delivered.
                let finished = self
                    .live
                    .iter()
                    .all(|task| task.closed || task.receiver.is_closed());
                // Every task was dropped by the batcher, so it has nothing
                // left to schedule and would wait for admissions forever.
                if finished && self.sender.take().is_some() {
                    self.released_in_step = true;
                }
            }
            match self.reports.recv_timeout(if self.releasing { POLL } else { WATCHDOG }) {
                Ok(report) => break report,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if self.releasing => {}
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    // Unreachable for a correct script: an explicit Forward
                    // step must leave work in flight. Release the batcher so
                    // the thread can end, and report the script bug.
                    self.sender = None;
                    let error = match self.reports.recv() {
                        Ok(Report::Forwarded { error: Some(error), .. }) => Some(error),
                        _ => None,
                    };
                    bail!(
                        "{}: step {}: forward blocked on the open admission channel{}",
                        self.scenario.name,
                        self.step_index,
                        error.map_or_else(String::new, |error| format!(" ({error})"))
                    );
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    bail!("{}: batcher thread exited", self.scenario.name)
                }
            }
        };
        let (calls, pages_available, min_pages_available) = match report {
            Report::Forwarded { error, calls, pages_available, min_pages_available } => {
                self.last_forward_error = error;
                (calls, pages_available, min_pages_available)
            }
            Report::Failed(message) => return Err(HarnessError(message)),
            Report::Constructed { .. } => {
                return Err(HarnessError("unexpected report from the batcher thread".into()))
            }
        };

        let mut rows = 0;
        let mut all_continue = None;
        for call in &calls {
            match call {
                // Slot reservations precede the batch they admit.
                J::Arr(items) if matches!(items.first(), Some(J::Str(name)) if name == "reserve_slot") => {
                    if let Some(J::U64(slot)) = items.get(1) {
                        self.slots.reserved(*slot as u16);
                    }
                }
                J::Obj(pairs) if field(pairs, "call") == Some(&J::str("do_forward")) => {
                    let Some(J::Arr(batch)) = field(pairs, "batch") else {
                        continue;
                    };
                    rows = batch.len();
                    all_continue = Some(
                        !batch.is_empty()
                            && batch.iter().all(|row| match row {
                                J::Obj(fields) => {
                                    field(fields, "kind") == Some(&J::str("continue"))
                                }
                                _ => false,
                            }),
                    );
                    // Rows arrive in descending position order, so replays
                    // are judged against the state before this batch.
                    let starts: Vec<(u16, bool)> = batch
                        .iter()
                        .filter_map(|row| {
                            let J::Obj(fields) = row else {
                                return None;
                            };
                            let slot = match field(fields, "cache_slot") {
                                Some(J::U64(slot)) => *slot as u16,
                                _ => return None,
                            };
                            let at_start = matches!(
                                (field(fields, "position"), field(fields, "cache_page")),
                                (Some(J::U64(0)), Some(_))
                            );
                            Some((slot, at_start))
                        })
                        .collect();
                    for (slot, at_start) in &starts {
                        if *at_start && self.slots.starts_replay(*slot) {
                            self.stats.replays += 1;
                        }
                    }
                    for (slot, _) in &starts {
                        self.slots.seen(*slot);
                    }
                }
                _ => {}
            }
        }
        self.stats.rows += rows;
        let used = self.scenario.executor.page_cnt.saturating_sub(min_pages_available);
        self.stats.max_pages_used = self.stats.max_pages_used.max(used);

        let mut record = obj! {
            "step" => self.step_index,
            "action" => "forward",
            "queued_before" => queued,
            "calls" => calls,
            "batch_rows" => rows,
            "all_continue" => all_continue,
            "pages_available_low" => min_pages_available,
            "pages_available_after" => pages_available,
        };
        let failed = self.last_forward_error.is_some();
        if let J::Obj(pairs) = &mut record {
            if let Some(error) = &self.last_forward_error {
                pairs.push(("error".to_string(), J::str(error.clone())));
            }
            if self.released_in_step {
                pairs.push(("admission_released".to_string(), J::Bool(true)));
            }
        }
        if !failed {
            self.stats.forwards += 1;
        }
        self.collect_tokens(&mut record);
        self.record_step(record);
        Ok(())
    }

    /// Tasks waiting in the admission channel.
    fn receiver_len(&self) -> usize {
        self.sender
            .as_ref()
            .map_or(0, |sender| sender.max_capacity() - sender.capacity())
    }

    /// Drains every open response channel into `record` and the stats.
    fn collect_tokens(&mut self, record: &mut J) {
        let mut emitted = Vec::new();
        let mut released = Vec::new();
        for index in 0..self.live.len() {
            if self.live[index].closed {
                continue;
            }
            let mut got = Vec::new();
            loop {
                match self.live[index].receiver.try_recv() {
                    Ok(token) => got.push(token),
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        self.live[index].closed = true;
                        break;
                    }
                }
            }
            let task = &mut self.live[index];
            task.tokens.extend(got.iter().copied());
            *self.stats.tokens.entry(task.spec.name).or_insert(0) += got.len();
            if !got.is_empty() {
                emitted.push((task.spec.name.to_string(), got.clone().into()));
            }
            if task.closed {
                released.push(task.spec.name.to_string());
            }
        }
        if let J::Obj(pairs) = record {
            pairs.push(("tokens".to_string(), J::Obj(emitted)));
            pairs.push(("released".to_string(), released.into()));
        }
    }

    fn run(mut self) -> Result<(J, J, Stats)> {
        let steps = self.scenario.steps.clone();
        for step in &steps {
            match step {
                Step::Send(name) => self.send(name)?,
                Step::Forward => self.forward()?,
                Step::Disconnect(name) => self.disconnect(name)?,
                Step::CloseAdmission => self.close_admission(),
                Step::Drain => {
                    self.releasing = true;
                    let mut bound = 0;
                    while self.last_forward_error.as_deref() != Some("Sender disconnected") {
                        if bound == DRAIN_LIMIT {
                            // A scenario that can never run empty is a script
                            // bug; keep its partial trace for debugging.
                            if let Some(dir) = std::env::var_os("INFIRE_HARNESS_DEBUG_DIR") {
                                let path = std::path::Path::new(&dir)
                                    .join(format!("{}.json", self.scenario.name));
                                std::fs::write(path, J::Arr(self.steps.clone()).to_pretty())?;
                            }
                            bail!(
                                "{}: drain did not empty the batcher within {DRAIN_LIMIT} forwards",
                                self.scenario.name
                            );
                        }
                        self.forward()?;
                        bound += 1;
                    }
                    self.releasing = false;
                }
            }
        }
        self.finish()
    }

    fn send(&mut self, name: &'static str) -> Result<()> {
        let spec = self
            .scenario
            .tasks
            .iter()
            .find(|task| task.name == name)
            .ok_or_else(|| HarnessError(format!("{}: unknown task {name}", self.scenario.name)))?
            .clone();
        let (task, receiver) = spec.build();
        let outcome = match &self.sender {
            Some(sender) => match sender.try_send(task) {
                Ok(()) => "queued",
                Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => "full",
                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => "closed",
            },
            None => "closed",
        };
        if outcome == "queued" {
            self.live.push(LiveTask {
                spec,
                receiver,
                tokens: Vec::new(),
                closed: false,
            });
        } else {
            // The task was refused; its channel closes with it.
            drop(receiver);
        }
        let step = self.step_index;
        self.record_step(obj! {"step" => step, "action" => "send", "task" => name, "outcome" => outcome});
        Ok(())
    }

    fn disconnect(&mut self, name: &'static str) -> Result<()> {
        let task = self
            .live
            .iter_mut()
            .find(|task| task.spec.name == name)
            .ok_or_else(|| HarnessError(format!("{}: unknown task {name}", self.scenario.name)))?;
        task.receiver.close();
        task.closed = true;
        let step = self.step_index;
        self.record_step(obj! {"step" => step, "action" => "disconnect", "task" => name});
        Ok(())
    }

    fn close_admission(&mut self) {
        self.sender = None;
        let step = self.step_index;
        self.record_step(obj! {"step" => step, "action" => "close_admission"});
    }

    fn finish(self) -> Result<(J, J, Stats)> {
        let Self {
            scenario,
            steps,
            stats,
            live,
            ..
        } = self;
        let expect = &scenario.expect;
        // While the expectation table is being written, every open channel
        // counts as an expected stall; afterwards only the listed tasks do.
        let dumping = std::env::var_os("INFIRE_HARNESS_DUMP_EXPECT").is_some();
        let mut stats = stats;
        stats.unreleased = live
            .iter()
            .filter(|task| !task.closed)
            .map(|task| task.spec.name)
            .collect();
        let stalled_list = |name: &'static str| {
            if dumping {
                stats.unreleased.contains(&name)
            } else {
                expect.unreleased.contains(&name)
            }
        };
        let mut checked = Vec::new();
        for (what, actual, expected) in [
            ("forwards", stats.forwards, expect.forwards),
            ("rows", stats.rows, expect.rows),
            ("max_pages_used", stats.max_pages_used, expect.max_pages_used),
            ("replays", stats.replays, expect.replays),
        ] {
            if let Some(expected) = expected {
                ensure!(
                    actual == expected,
                    "{}: {what} is {actual}, the scenario expects {expected}",
                    scenario.name
                );
                checked.push(obj! {"check" => what, "expected" => expected, "actual" => actual});
            }
        }
        for (name, count) in &expect.tokens {
            let actual = stats.tokens.get(name).copied().unwrap_or(0);
            ensure!(
                actual == *count,
                "{}: task {name} received {actual} tokens, the scenario expects {count}",
                scenario.name
            );
            checked.push(obj! {"check" => "tokens", "task" => *name, "expected" => *count, "actual" => actual});
        }
        for task in &live {
            let stalled = stalled_list(task.spec.name);
            ensure!(
                task.closed != stalled,
                "{}: task {} is {}, the scenario expects the opposite",
                scenario.name,
                task.spec.name,
                if task.closed { "released" } else { "still waiting" }
            );
        }
        for name in &stats.unreleased {
            ensure!(
                stalled_list(*name),
                "{}: task {name} is still waiting; the script must release it or expect the stall",
                scenario.name
            );
        }
        let stats_json = stats.json();
        let trace = obj! {
            "schema" => "infire.golden.batch_traces.scenario/1",
            "name" => scenario.name,
            "note" => scenario.note,
            "executor" => scenario.executor.json(),
            "batcher" => obj! {
                "separate_prefill_jobs" => scenario.separate_prefill_jobs,
                "kv_admission" => scenario.kv_admission,
                "channel_capacity" => scenario.channel_capacity,
                "tokens_per_page" => TOKENS_PER_PAGE,
            },
            "tasks" => scenario.tasks.iter().map(|task| task.json()).collect::<Vec<J>>(),
            "steps" => steps,
            "stats" => stats_json.clone(),
            "asserted" => checked,
            "final" => live
                .iter()
                .map(|task| {
                    obj! {
                        "name" => task.spec.name,
                        "tokens" => task.tokens.clone(),
                        "token_count" => task.tokens.len(),
                        "channel_closed" => task.closed,
                    }
                })
                .collect::<Vec<J>>(),
        };
        Ok((trace, stats_json, stats))
    }
}

/// Guards against a scenario that can never reach an idle batcher.
const DRAIN_LIMIT: usize = 10_000;

fn scenarios() -> Result<Vec<Scenario>> {
    use Step::*;
    fn s(
        name: &'static str,
        note: &'static str,
        executor: ExecutorConfig,
        separate: bool,
        tasks: Vec<TaskSpec>,
        steps: Vec<Step>,
    ) -> Scenario {
        Scenario {
            name,
            note,
            executor,
            separate_prefill_jobs: separate,
            kv_admission: false,
            channel_capacity: 256,
            tasks,
            steps,
            expect: Expect::default(),
        }
    }
    let t = TaskSpec::new;
    let eos = |rules: Vec<(u16, u32)>| ExecutorConfig::depth(1).with(move |c| c.eos_rules = rules);

    let mut scenarios = vec![
        s(
            "pp1_single_task",
            "PP1 with pre-retirement (the default at depth 1): a 5-token prompt, 3 generated tokens.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 5, 3)],
            vec![Send("a"), Forward, Forward, Drain],
        ),
        s(
            "pp1_single_task_without_pre_retirement",
            "PP1 without the pre-retirement hook: the normal delayed cadence, one submission behind.",
            ExecutorConfig::depth(1).with(|c| c.pre_retirement_supported = false),
            false,
            vec![t("a", 5, 3)],
            vec![Send("a"), Drain],
        ),
        s(
            "pp1_single_task_max_tokens_one",
            "The token sampled from the last prompt row is the only token: the task finishes as soon as it is retired.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 5, 1)],
            vec![Send("a"), Drain],
        ),
        s(
            "pp1_two_tasks_staggered",
            "A second request arrives while the first decodes; it prefills in a mixed batch.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 5, 4), t("b", 7, 3)],
            vec![Send("a"), Forward, Send("b"), Drain],
        ),
        s(
            "pp1_concurrent_admissions",
            "Four requests of different prompt lengths admitted together share one prefill batch; prefill rows are submitted in descending position order.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 3, 3), t("b", 5, 3), t("c", 2, 2), t("d", 9, 4)],
            vec![Send("a"), Send("b"), Send("c"), Send("d"), Drain],
        ),
        s(
            "pp1_explicit_continuation_state",
            "PP1 executor that advertises the explicit continuation side channel, with pre-retirement.",
            ExecutorConfig::depth(1).with(|c| c.explicit_continuation_state = true),
            false,
            vec![t("a", 5, 3), t("b", 3, 2)],
            vec![Send("a"), Forward, Send("b"), Drain],
        ),
        s(
            "pp1_eos_on_first_sample",
            "The last prompt row (position 4) samples EOS: the task ends without receiving a token.",
            eos(vec![(0, 4)]),
            false,
            vec![t("a", 5, 10)],
            vec![Send("a"), Drain],
        ),
        s(
            "pp1_eos_ends_generation",
            "An EOS rule ends task a after its second sampled token (position 6) although max_tokens is 10.",
            eos(vec![(0, 6)]),
            false,
            vec![t("a", 5, 10)],
            vec![Send("a"), Drain],
        ),
        s(
            "pp1_ignore_eos",
            "Both tasks hit an EOS rule at position 6; only the task without ignore_eos stops, and is_eos is not even consulted for the other.",
            eos(vec![(0, 6), (1, 6)]),
            false,
            vec![t("a", 5, 10), t("b", 5, 10).with(|t| t.ignore_eos = true)],
            vec![Send("a"), Send("b"), Drain],
        ),
        s(
            "pp1_fixed_eos_token",
            "Every sampled token is the EOS token: the first sample already ends each task, so no token is delivered.",
            ExecutorConfig::depth(1).with(|c| c.fixed_sample_token = Some(EOS_TOKEN)),
            false,
            vec![t("a", 5, 10), t("b", 4, 10)],
            vec![Send("a"), Send("b"), Drain],
        ),
        s(
            "pp1_disconnect_before_prefill",
            "The client disconnects before the forward: the request is dropped at admission and never enters a batch.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 5, 3)],
            vec![Send("a"), Disconnect("a"), Drain],
        ),
        s(
            "pp1_disconnect_during_decode",
            "The client disconnects during decode: the sample in flight is accounted, then the task is removed at its next visit and its slot and pages are released.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 5, 20), t("b", 5, 20)],
            vec![Send("a"), Send("b"), Forward, Forward, Disconnect("a"), Drain],
        ),
        s(
            "pp1_sampling_params_and_penalties",
            "Sampling parameters, penalties and seeds propagate to every row; penalty_tokens is the processed history (the prompt on the last prefill row, prompt plus sampled tokens on decode rows).",
            ExecutorConfig::depth(1),
            false,
            vec![
                t("a", 5, 3).with(|t| {
                    t.temperature = 0.7;
                    t.top_k = 40;
                    t.top_p = 0.9;
                    t.penalties = Some((0.1, 1.2, 0.3));
                    t.seed = 7;
                }),
                t("b", 4, 3).with(|t| {
                    t.seed = 8;
                    t.temperature = 1.5;
                    t.top_p = 0.5;
                    t.top_k = 5;
                }),
            ],
            vec![Send("a"), Send("b"), Drain],
        ),
        s(
            "pp1_long_generation_crosses_pages",
            "130 generated tokens reserve pages at positions 64 and 128 (cache_page on those rows).",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 5, 130)],
            vec![Send("a"), Drain],
        ),
        s(
            "pp2_two_stage_pipeline",
            "PP2: results are delayed by two submissions and every Continue row carries its explicit continuation state.",
            ExecutorConfig::depth(2),
            false,
            vec![t("a", 5, 4)],
            vec![Send("a"), Drain],
        ),
        s(
            "pp2_without_explicit_continuation_state",
            "PP2 executor that does not ask for the continuation side channel.",
            ExecutorConfig::depth(2).with(|c| c.explicit_continuation_state = false),
            false,
            vec![t("a", 5, 4)],
            vec![Send("a"), Drain],
        ),
        s(
            "pp3_pipeline",
            "Three pipeline stages; a second request joins while the first is in flight.",
            ExecutorConfig::depth(3),
            false,
            vec![t("a", 5, 4), t("b", 3, 3)],
            vec![Send("a"), Forward, Send("b"), Drain],
        ),
        s(
            "pp2_long_and_short_interleaved",
            "A chunked 300-token prefill interleaves with short requests across two stages.",
            ExecutorConfig::depth(2),
            false,
            vec![t("a", 300, 20), t("b", 3, 2), t("c", 10, 2)],
            vec![Send("a"), Forward, Forward, Send("b"), Send("c"), Drain],
        ),
        s(
            "chunked_prefill_200_tokens",
            "A 200-token prompt is prefilled in whole 64-token pages: 64, 64, 64, then 8 rows with the sampled last row.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 200, 3)],
            vec![Send("a"), Drain],
        ),
        s(
            "chunked_prefill_batch_128",
            "The same prompt with a 128-row batch: 128 rows, then 72.",
            ExecutorConfig::depth(1).with(|c| c.max_batch_sz = 128),
            false,
            vec![t("a", 200, 3)],
            vec![Send("a"), Drain],
        ),
        s(
            "chunked_prefill_two_tasks_one_batch",
            "Two 40-token prompts: the second does not fit the 24 rows left in the first batch and waits for the next.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 40, 2), t("b", 40, 2)],
            vec![Send("a"), Send("b"), Drain],
        ),
        s(
            "batch_size_limit_8",
            "A batch of at most 8 rows: three 4-token prompts need two forwards.",
            ExecutorConfig::depth(1).with(|c| c.max_batch_sz = 8),
            false,
            vec![t("a", 4, 2), t("b", 4, 2), t("c", 4, 2)],
            vec![Send("a"), Send("b"), Send("c"), Drain],
        ),
        s(
            "prefill_page_headroom_blocks_second_task",
            "18 pages: the first task's 100-token prompt needs 2 pages, the second needs 2 + 16 spare pages with 17 left and waits for the first to finish.",
            ExecutorConfig::depth(1).with(|c| c.page_cnt = 18),
            false,
            vec![t("a", 100, 1), t("b", 100, 1)],
            vec![Send("a"), Send("b"), Drain],
        ),
        s(
            "prefill_waits_for_decode_pages",
            "18 pages: a decoding task that prefilled two pages leaves 16, one short of the headroom a new prefill needs.",
            ExecutorConfig::depth(1).with(|c| c.page_cnt = 18),
            false,
            vec![t("a", 70, 6), t("b", 10, 1)],
            vec![Send("a"), Forward, Send("b"), Drain],
        ),
        s(
            "prefill_stalls_when_headroom_is_exhausted",
            "18 pages and a 130-token prompt: the first 64-row chunk takes a page and the continuation needs 2 + 16 pages with 17 left. Every further forward submits an empty batch; at this reference commit the request never progresses.",
            ExecutorConfig::depth(1).with(|c| c.page_cnt = 18),
            false,
            vec![t("a", 130, 1)],
            vec![Send("a"), Forward, Forward, Forward],
        ),
        s(
            "eviction_recomputes_evicted_task",
            "34 pages with alignment 2: two 520-token generations exhaust the cache at position 512, the task that cannot get a page evicts itself, and its whole history is recomputed in nine chunks once the other task finished.",
            ExecutorConfig::depth(1).with(|c| {
                c.page_cnt = 34;
                c.page_alignment = 2;
            }),
            false,
            vec![t("a", 10, 520), t("b", 10, 520)],
            vec![Send("a"), Send("b"), Drain],
        ),
        s(
            "separate_prefill_jobs_pp1",
            "separate_prefill_jobs on a one-stage pipeline: each prefill job gets its own batch.",
            ExecutorConfig::depth(1),
            true,
            vec![t("a", 10, 3), t("b", 10, 3), t("c", 10, 3)],
            vec![Send("a"), Send("b"), Send("c"), Drain],
        ),
        s(
            "separate_prefill_jobs_pp2",
            "separate_prefill_jobs on PP2: prefill jobs are spread over the two microbatches.",
            ExecutorConfig::depth(2),
            true,
            vec![t("a", 10, 3), t("b", 10, 3), t("c", 10, 3)],
            vec![Send("a"), Send("b"), Send("c"), Drain],
        ),
        s(
            "separate_prefill_jobs_with_active_decode",
            "separate_prefill_jobs with a decoding task: the new prefill does not merge into the decode batch.",
            ExecutorConfig::depth(1),
            true,
            vec![t("a", 10, 5), t("b", 10, 3)],
            vec![Send("a"), Forward, Send("b"), Drain],
        ),
        s(
            "merged_jobs_with_active_decode",
            "The default profile: a new prefill merges into the batch of the decoding task.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 10, 5), t("b", 10, 3)],
            vec![Send("a"), Forward, Send("b"), Drain],
        ),
        Scenario {
            kv_admission: true,
            ..s(
                "kv_admission_defers_second_task",
                "INFIRE_KV_ADMISSION=1 with 18 pages (budget 2): the first task reserves both pages for its whole request, the second is deferred until the reservation is released.",
                ExecutorConfig::depth(1).with(|c| c.page_cnt = 18),
                false,
                vec![t("a", 64, 64), t("b", 10, 10)],
                vec![Send("a"), Send("b"), Drain],
            )
        },
        Scenario {
            kv_admission: true,
            ..s(
                "kv_admission_preserves_fifo",
                "INFIRE_KV_ADMISSION=1: the blocked head of the queue is retried before anything behind it, even a request that would fit.",
                ExecutorConfig::depth(1).with(|c| c.page_cnt = 18),
                false,
                vec![t("a", 10, 10), t("b", 64, 64), t("c", 10, 10)],
                vec![Send("a"), Forward, Send("b"), Send("c"), Drain],
            )
        },
        Scenario {
            kv_admission: true,
            ..s(
                "kv_admission_oversized_enters_idle_executor",
                "INFIRE_KV_ADMISSION=1: a request larger than the whole page budget has its reservation clipped to the budget, so it still enters an idle executor and then grows past the budget.",
                ExecutorConfig::depth(1).with(|c| c.page_cnt = 18),
                false,
                vec![t("a", 10, 140)],
                vec![Send("a"), Drain],
            )
        },
        s(
            "full_cache_slot_leaves_request_in_channel",
            "One cache slot: the second request stays in the admission channel until the first task releases the slot.",
            ExecutorConfig::depth(1).with(|c| c.max_slots = 1),
            false,
            vec![t("a", 5, 3), t("b", 5, 3)],
            vec![Send("a"), Send("b"), Drain],
        ),
        Scenario {
            channel_capacity: 2,
            ..s(
                "full_admission_channel_reports_backpressure",
                "A capacity-2 admission channel: the third send is refused while two requests are queued, and the refused task never runs.",
                ExecutorConfig::depth(1).with(|c| c.max_slots = 1),
                false,
                vec![t("a", 5, 3), t("b", 5, 3), t("c", 5, 3)],
                vec![Send("a"), Send("b"), Send("c"), Drain],
            )
        },
        s(
            "page_alignment_4",
            "Llama 4 style page alignment: every reservation takes a run of four pages.",
            ExecutorConfig::depth(1).with(|c| c.page_alignment = 4),
            false,
            vec![t("a", 5, 70), t("b", 5, 3)],
            vec![Send("a"), Send("b"), Drain],
        ),
        s(
            "invalid_requests_dropped_at_admission",
            "An empty prompt, max_tokens 0 and a prompt that fills the context are dropped at the scheduling boundary; the valid request runs.",
            ExecutorConfig::depth(1).with(|c| c.max_task_tokens = 64),
            false,
            vec![t("empty", 0, 1), t("zero", 3, 0), t("too_long", 64, 1), t("ok", 3, 2)],
            vec![Send("empty"), Send("zero"), Send("too_long"), Send("ok"), Drain],
        ),
        s(
            "max_tokens_capped_by_context",
            "tokens_left = min(max_context - prompt_len, max_tokens): a 5-token prompt in a 64-token context generates at most 59 tokens.",
            ExecutorConfig::depth(1).with(|c| c.max_task_tokens = 64),
            false,
            vec![t("a", 5, 100)],
            vec![Send("a"), Drain],
        ),
        s(
            "admission_closed_mid_generation",
            "Closing admission while a task is generating: the next forward pre-retires its result, then fails with Sender disconnected before submitting. The task stays in the batcher and is never released.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 5, 20)],
            vec![Send("a"), Forward, Forward, CloseAdmission, Forward, Forward],
        ),
        s(
            "admission_closed_before_any_task",
            "Closing admission with an idle batcher: the first forward pre-retires the empty pipeline and then fails with Sender disconnected before submitting. The PP1 queue stays pre-retired, so every later forward is rejected by the executor, exactly as the reference CUDA executor rejects the hook without a pending submission.",
            ExecutorConfig::depth(1),
            false,
            vec![],
            vec![CloseAdmission, Forward, Forward],
        ),
        s(
            "mixed_prompt_lengths_decode_order",
            "Prefills of 70, 5 and 30 tokens: decode tasks are kept in descending position order and the chunked one finishes one forward later.",
            ExecutorConfig::depth(1),
            false,
            vec![t("a", 70, 2), t("b", 5, 2), t("c", 30, 2)],
            vec![Send("a"), Send("b"), Send("c"), Drain],
        ),
    ];

    let expected = expectations();
    let dumping = std::env::var_os("INFIRE_HARNESS_DUMP_EXPECT").is_some();
    ensure!(
        dumping || expected.len() == scenarios.len(),
        "{} scenarios but {} expectations; regenerate the expectation table",
        scenarios.len(),
        expected.len()
    );
    for scenario in &mut scenarios {
        if let Some((_, expect)) = expected.iter().find(|(name, _)| *name == scenario.name) {
            scenario.expect = expect.clone();
        }
    }
    Ok(scenarios)
}

// EXPECT BEGIN
// Frozen per-scenario statistics. `INFIRE_HARNESS_DUMP_EXPECT=1 infire-harness
// generate batch-traces` prints this table from a run. It is committed so that
// a change in the reference's scheduling fails an assertion and shows up as a
// fixture diff, never as a silently different trace.
fn expectations() -> Vec<(&'static str, Expect)> {
    vec![
        ("pp1_single_task", Expect { forwards: Some(3), rows: Some(7), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 3)], unreleased: vec![] }),
        ("pp1_single_task_without_pre_retirement", Expect { forwards: Some(6), rows: Some(7), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 3)], unreleased: vec![] }),
        ("pp1_single_task_max_tokens_one", Expect { forwards: Some(1), rows: Some(5), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 1)], unreleased: vec![] }),
        ("pp1_two_tasks_staggered", Expect { forwards: Some(4), rows: Some(17), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 4), ("b", 3)], unreleased: vec![] }),
        ("pp1_concurrent_admissions", Expect { forwards: Some(4), rows: Some(27), max_pages_used: Some(4), replays: Some(0), tokens: vec![("a", 3), ("b", 3), ("c", 2), ("d", 4)], unreleased: vec![] }),
        ("pp1_explicit_continuation_state", Expect { forwards: Some(3), rows: Some(11), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 3), ("b", 2)], unreleased: vec![] }),
        ("pp1_eos_on_first_sample", Expect { forwards: Some(1), rows: Some(5), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 0)], unreleased: vec![] }),
        ("pp1_eos_ends_generation", Expect { forwards: Some(3), rows: Some(7), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 2)], unreleased: vec![] }),
        ("pp1_ignore_eos", Expect { forwards: Some(10), rows: Some(21), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 2), ("b", 10)], unreleased: vec![] }),
        ("pp1_fixed_eos_token", Expect { forwards: Some(1), rows: Some(9), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 0), ("b", 0)], unreleased: vec![] }),
        ("pp1_disconnect_before_prefill", Expect { forwards: Some(0), rows: Some(0), max_pages_used: Some(0), replays: Some(0), tokens: vec![], unreleased: vec![] }),
        ("pp1_disconnect_during_decode", Expect { forwards: Some(20), rows: Some(30), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 1), ("b", 20)], unreleased: vec![] }),
        ("pp1_sampling_params_and_penalties", Expect { forwards: Some(3), rows: Some(13), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 3), ("b", 3)], unreleased: vec![] }),
        ("pp1_long_generation_crosses_pages", Expect { forwards: Some(130), rows: Some(134), max_pages_used: Some(3), replays: Some(0), tokens: vec![("a", 130)], unreleased: vec![] }),
        ("pp2_two_stage_pipeline", Expect { forwards: Some(16), rows: Some(8), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 4)], unreleased: vec![] }),
        ("pp2_without_explicit_continuation_state", Expect { forwards: Some(16), rows: Some(8), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 4)], unreleased: vec![] }),
        ("pp3_pipeline", Expect { forwards: Some(24), rows: Some(13), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 4), ("b", 3)], unreleased: vec![] }),
        ("pp2_long_and_short_interleaved", Expect { forwards: Some(84), rows: Some(334), max_pages_used: Some(7), replays: Some(0), tokens: vec![("a", 20), ("b", 2), ("c", 2)], unreleased: vec![] }),
        ("chunked_prefill_200_tokens", Expect { forwards: Some(6), rows: Some(202), max_pages_used: Some(4), replays: Some(0), tokens: vec![("a", 3)], unreleased: vec![] }),
        ("chunked_prefill_batch_128", Expect { forwards: Some(4), rows: Some(202), max_pages_used: Some(4), replays: Some(0), tokens: vec![("a", 3)], unreleased: vec![] }),
        ("chunked_prefill_two_tasks_one_batch", Expect { forwards: Some(3), rows: Some(82), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 2), ("b", 2)], unreleased: vec![] }),
        ("batch_size_limit_8", Expect { forwards: Some(3), rows: Some(15), max_pages_used: Some(3), replays: Some(0), tokens: vec![("a", 2), ("b", 2), ("c", 2)], unreleased: vec![] }),
        ("prefill_page_headroom_blocks_second_task", Expect { forwards: Some(4), rows: Some(200), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 1), ("b", 1)], unreleased: vec![] }),
        ("prefill_waits_for_decode_pages", Expect { forwards: Some(8), rows: Some(85), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 6), ("b", 1)], unreleased: vec![] }),
        ("prefill_stalls_when_headroom_is_exhausted", Expect { forwards: Some(3), rows: Some(64), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 0)], unreleased: vec!["a"] }),
        ("eviction_recomputes_evicted_task", Expect { forwards: Some(545), rows: Some(1570), max_pages_used: Some(34), replays: Some(1), tokens: vec![("a", 520), ("b", 520)], unreleased: vec![] }),
        ("separate_prefill_jobs_pp1", Expect { forwards: Some(5), rows: Some(36), max_pages_used: Some(3), replays: Some(0), tokens: vec![("a", 3), ("b", 3), ("c", 3)], unreleased: vec![] }),
        ("separate_prefill_jobs_pp2", Expect { forwards: Some(14), rows: Some(36), max_pages_used: Some(3), replays: Some(0), tokens: vec![("a", 3), ("b", 3), ("c", 3)], unreleased: vec![] }),
        ("separate_prefill_jobs_with_active_decode", Expect { forwards: Some(5), rows: Some(26), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 5), ("b", 3)], unreleased: vec![] }),
        ("merged_jobs_with_active_decode", Expect { forwards: Some(5), rows: Some(26), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 5), ("b", 3)], unreleased: vec![] }),
        ("kv_admission_defers_second_task", Expect { forwards: Some(74), rows: Some(146), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 64), ("b", 10)], unreleased: vec![] }),
        ("kv_admission_preserves_fifo", Expect { forwards: Some(84), rows: Some(165), max_pages_used: Some(2), replays: Some(0), tokens: vec![("a", 10), ("b", 64), ("c", 10)], unreleased: vec![] }),
        ("kv_admission_oversized_enters_idle_executor", Expect { forwards: Some(140), rows: Some(149), max_pages_used: Some(3), replays: Some(0), tokens: vec![("a", 140)], unreleased: vec![] }),
        ("full_cache_slot_leaves_request_in_channel", Expect { forwards: Some(6), rows: Some(14), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 3), ("b", 3)], unreleased: vec![] }),
        ("full_admission_channel_reports_backpressure", Expect { forwards: Some(6), rows: Some(14), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 3), ("b", 3)], unreleased: vec![] }),
        ("page_alignment_4", Expect { forwards: Some(70), rows: Some(81), max_pages_used: Some(8), replays: Some(0), tokens: vec![("a", 70), ("b", 3)], unreleased: vec![] }),
        ("invalid_requests_dropped_at_admission", Expect { forwards: Some(2), rows: Some(4), max_pages_used: Some(1), replays: Some(0), tokens: vec![("empty", 0), ("ok", 2), ("too_long", 0), ("zero", 0)], unreleased: vec![] }),
        ("max_tokens_capped_by_context", Expect { forwards: Some(59), rows: Some(63), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 59)], unreleased: vec![] }),
        ("admission_closed_mid_generation", Expect { forwards: Some(2), rows: Some(6), max_pages_used: Some(1), replays: Some(0), tokens: vec![("a", 2)], unreleased: vec!["a"] }),
        ("admission_closed_before_any_task", Expect { forwards: Some(0), rows: Some(0), max_pages_used: Some(0), replays: Some(0), tokens: vec![], unreleased: vec![] }),
        ("mixed_prompt_lengths_decode_order", Expect { forwards: Some(3), rows: Some(108), max_pages_used: Some(4), replays: Some(0), tokens: vec![("a", 2), ("b", 2), ("c", 2)], unreleased: vec![] }),
    ]
}
// EXPECT END
