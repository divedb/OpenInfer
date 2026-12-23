//! CPU PP1 counterpart of benchmarks/scheduler_bench.cc. No CUDA work.
use infire::{
    BatchInstruction, KVCachePage, KVCacheSlot, KVPageManager, ModelExecutor, TOKENS_PER_PAGE,
};
use infire_server::{batcher::Batcher, service::InfireTask};
use std::hint::black_box;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

const STEPS: usize = 128;
const PROMPT: usize = 8;

// Retain the same per-submission traces as the C++ MockExecutor. Without
// these writes the comparison would charge trace collection to C++ alone.
#[derive(Default)]
struct Submission {
    slots: Vec<u16>,
    continuations: Vec<(usize, u32, Option<usize>)>,
    samples: Vec<(usize, u32)>,
    size: usize,
}

struct Mock {
    pages: KVPageManager,
    capacity: usize,
    pending: Vec<Option<u32>>,
    trace: Vec<Submission>,
}

impl ModelExecutor for Mock {
    fn retire_pending_result(&mut self, dst: &mut [u32]) -> infire::Result<Option<usize>> {
        let extent = self.pending.len();
        for (i, value) in std::mem::take(&mut self.pending).into_iter().enumerate() {
            if let Some(token) = value {
                dst[i] = token;
            }
        }
        Ok(Some(extent))
    }

    fn do_forward(&mut self, batch: &[BatchInstruction], _: &mut [u32]) -> infire::Result<usize> {
        let mut log = Submission {
            size: batch.len(),
            ..Default::default()
        };
        for (i, row) in batch.iter().enumerate() {
            if let BatchInstruction::Continue {
                position, cache_page, ..
            } = row
            {
                log.continuations.push((i, *position, *cache_page));
            }
        }
        for row in batch {
            if let BatchInstruction::Token { cache_slot, .. } = row {
                log.slots.push(*cache_slot);
            }
        }
        for (i, row) in batch.iter().enumerate() {
            if !matches!(row, BatchInstruction::Token { prefill: true, .. }) {
                let token = 1_000_000 + 10_000 * self.trace.len() as u32 + i as u32;
                self.pending.resize(i + 1, None);
                self.pending[i] = Some(token);
                log.samples.push((i, token));
            }
        }
        // Every iteration must service the advertised workload.
        if !self.trace.is_empty() {
            assert_eq!(log.size, self.capacity);
        }
        self.trace.push(black_box(log));
        Ok(0)
    }

    fn reserve_slot(&mut self) -> Option<KVCacheSlot> {
        self.pages.reserve_slot()
    }

    fn reserve_page(&mut self, _: usize) -> Option<KVCachePage> {
        self.pages.reserve_page_with_alignment(1)
    }

    fn pages_required(&self, _: usize, remaining: usize) -> usize {
        remaining.div_ceil(TOKENS_PER_PAGE)
    }

    fn availabe_pages(&self) -> usize {
        self.pages.pages_avalable()
    }

    fn total_pages(&self) -> usize {
        self.pages.total_pages()
    }

    fn is_eos(&self, _: u32) -> bool {
        false
    }

    fn max_task_pages(&self) -> usize {
        1024
    }

    fn max_task_tokens(&self) -> usize {
        1024 * TOKENS_PER_PAGE
    }

    fn max_batch_sz(&self) -> usize {
        self.capacity
    }

    fn pipeline_depth(&self) -> usize {
        1
    }
}

fn window(active: usize, incoming: usize, penalties: bool) -> Duration {
    let slots = active + incoming;
    let mock = Mock {
        pages: KVPageManager::new(slots, slots * 4),
        capacity: active + incoming * PROMPT,
        pending: Vec::new(),
        trace: Vec::new(),
    };
    let mut batcher = Batcher::new(Box::new(mock), false);
    let (sender, mut queue) = mpsc::channel(slots);
    let mut responses = Vec::new();
    let mut enqueue = |count, len, max_tokens| {
        for i in 0..count {
            let (response_sender, receiver) = mpsc::unbounded_channel();
            sender
                .try_send(InfireTask {
                    prompt: vec![i as u32; len],
                    temperature: 0.7,
                    top_k: u32::MAX,
                    top_p: 0.9,
                    presence_penalty: penalties.then_some(0.4),
                    repetition_penalty: penalties.then_some(1.2),
                    frequency_penalty: None,
                    seed: Some(0),
                    response_sender,
                    max_tokens,
                    ignore_eos: true,
                })
                .unwrap();
            responses.push(receiver);
        }
    };
    enqueue(active, 1, STEPS + 2);
    batcher.forward(&mut queue).unwrap();
    assert!(queue.is_empty());
    let mut total = Duration::ZERO;
    let start = Instant::now();
    for _ in 0..STEPS {
        if incoming == 0 {
            batcher.forward(&mut queue).unwrap();
        } else {
            enqueue(incoming, PROMPT, 1);
            let step = Instant::now();
            batcher.forward(&mut queue).unwrap();
            assert!(queue.is_empty());
            total += step.elapsed();
        }
    }
    if incoming == 0 {
        start.elapsed()
    } else {
        total
    }
}

fn main() {
    for (active, incoming, penalties) in [
        (1, 0, false),
        (64, 0, false),
        (512, 0, false),
        (1024, 0, false),
        (1024, 0, true),
        (1, 64, false),
        (1, 512, false),
    ] {
        window(active, incoming, penalties);
        let mut trials = [Duration::ZERO; 5];
        for sample in &mut trials {
            *sample = window(active, incoming, penalties);
        }
        let samples_ns = trials.map(|time| time.as_secs_f64() * 1e9 / STEPS as f64);
        trials.sort();
        println!(
            "active={active} incoming={incoming} penalties={penalties} median_ns={:.1} samples_ns={samples_ns:?}",
            trials[2].as_secs_f64() * 1e9 / STEPS as f64
        );
    }
}
