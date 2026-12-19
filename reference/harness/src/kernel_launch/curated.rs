//! The curated part of the launch table: launch tuples of the Llama 3 dense
//! path for representative shapes.
//!
//! Every number is read from the cited source lines. The generator checks
//! each anchor against the reference text, each entry against the extracted
//! inventory site, and the copied launch-parameter code against its source.

use std::path::Path;

use super::{Anchor, FnDef, Site, Sources, check_anchor, helpers_of};
use crate::json::J;
use crate::reference::attention::{attention_smem, prefill_tiling};

use crate::util::Result;
use crate::{TOKENS_PER_PAGE, ensure, obj};

const ATTENTION: &str = "infire/src/cuda/kernels/attention.rs";
const RMSNORM: &str = "infire/src/cuda/kernels/rmsnorm.rs";
const GATHER: &str = "infire/src/cuda/kernels/gather_embeddings.rs";
const SILU: &str = "infire/src/cuda/kernels/silu.rs";
const ROPE_SCATTER: &str = "infire/src/cuda/kernels/rope_scatter.rs";
const MERGE: &str = "infire/src/cuda/kernels/merge_params.rs";
const GEMV: &str = "infire/src/cuda/kernels/gemv.rs";
const KERNELS_MOD: &str = "infire/src/cuda/kernels/mod.rs";
const LIB: &str = "infire/src/lib.rs";
const MODEL_CONFIG: &str = "infire-model-bundle/src/model_config.rs";
const DTYPE: &str = "infire-model-bundle/src/dtype.rs";
const LLAMA3_LAYER: &str = "infire/src/cuda/transforms/llama3_layer.rs";
const SELF_ATTN: &str = "infire/src/cuda/transforms/self_attention.rs";
const MLP: &str = "infire/src/cuda/transforms/mlp.rs";
const RMSNORM_T: &str = "infire/src/cuda/transforms/rmsnorm.rs";
const EMBEDDINGS: &str = "infire/src/cuda/transforms/embeddings.rs";
const LOADER: &str = "infire/src/cuda/loader.rs";
const CUDA: &str = "infire/src/cuda.rs";

/// Dimensions of Llama 3.1 8B, which the reference's own `llama_3_mock_cfg`
/// uses. `head_dim` is the fallback `hidden_size / num_attention_heads`.
struct Dims {
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    intermediate: usize,
    max_pos: usize,
    vocab: usize,
    head_dim: usize,
    q_len: usize,
    kv_len: usize,
}

const TP: usize = 1;
/// KV pages of the example cache; the kernel names embed it.
const PAGE_CNT: usize = 1024;

fn dims() -> Dims {
    let hidden = 4096;
    let heads = 32 / TP;
    let kv_heads = 8 / TP;
    let head_dim = hidden / 32;
    Dims {
        hidden,
        heads,
        kv_heads,
        intermediate: 14336,
        max_pos: 131072,
        vocab: 128256,
        head_dim,
        q_len: heads * head_dim,
        kv_len: kv_heads * head_dim,
    }
}

const A: fn(&'static str, usize, usize, &'static str) -> Anchor = |file, start, end, needle| Anchor {
    file,
    lines: (start, end),
    needle,
};

/// A curated launch tuple for one site and batch shape.
struct Launch {
    name: String,
    site: &'static str,
    /// Builder methods of the site's chain, in order.
    chain: &'static [&'static str],
    /// `(helper, body)` the site must resolve to.
    helpers: &'static [(&'static str, &'static str)],
    batch: usize,
    inputs: Vec<(&'static str, J)>,
    kernel: String,
    grid: [usize; 3],
    block: [usize; 3],
    smem: Option<usize>,
    cluster: Option<usize>,
    derivation: &'static str,
    anchors: Vec<Anchor>,
}

pub(super) fn table(reference: &Path, sites: &[Site], fns: &[FnDef]) -> Result<J> {
    let sources = Sources::load(
        reference,
        &[
            ATTENTION, RMSNORM, GATHER, SILU, ROPE_SCATTER, MERGE, GEMV, KERNELS_MOD, LIB,
            MODEL_CONFIG, DTYPE, LLAMA3_LAYER, SELF_ATTN, MLP, RMSNORM_T, EMBEDDINGS, LOADER, CUDA,
        ],
    )?;
    let d = dims();
    let dtype = <half::bf16 as infire_model_bundle::DTypeSupport>::INFIRE_TYPE;

    let config_anchors = [
        A(LIB, 231, 231, "pub fn llama_3_mock_cfg() -> ModelConfig {"),
        A(LIB, 238, 238, "hidden_size: 4096,"),
        A(LIB, 240, 240, "intermediate_size: 14336,"),
        A(LIB, 241, 241, "max_position_embeddings: 131072,"),
        A(LIB, 243, 243, "num_attention_heads: 32,"),
        A(LIB, 245, 245, "num_key_value_heads: 8,"),
        A(LIB, 256, 257, "vocab_size: 128256, head_dim: None,"),
        A(MODEL_CONFIG, 75, 78, "self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)"),
        A(DTYPE, 65, 69, r#"impl DTypeSupport for half::bf16 { const DTYPE: DType = DType::Bfloat16; const INFIRE_TYPE: &str = "bf16"; }"#),
        A(SELF_ATTN, 86, 86, "let tp_shards = tensor_parallelism.max(1);"),
        A(SELF_ATTN, 99, 104, "let head_dim = cfg.head_dim(); let kv_heads = cfg.num_key_value_heads / tp_shards; let attn_heads = cfg.num_attention_heads / tp_shards; let q_len = attn_heads * head_dim; let kv_len = kv_heads * head_dim;"),
        A(LLAMA3_LAYER, 58, 61, "AttentionKind::Full(cache_config.page_cnt), cache_config, RopeStyle::Neox, KqNormStyle::None,"),
    ];
    ensure!(dtype == "bf16", "bf16 is named {dtype:?}");
    ensure!(d.head_dim == 128 && d.q_len == 4096 && d.kv_len == 1024, "dims");

    // The copied launch-parameter code must still be the reference's.
    let copies = vec![
        check_copy(&sources, ATTENTION, 48, 77, "attention.rs prefill_tiling")?,
        check_copy(&sources, ATTENTION, 129, 154, "attention.rs smem")?,
    ];

    let mut launches = Vec::new();
    for prefill in [false, true] {
        let head_ratio = d.heads / d.kv_heads;
        let (bn, query_rows) = if prefill {
            prefill_tiling(head_ratio)
        } else {
            (8, head_ratio)
        };
        let batch_per_iter = query_rows / head_ratio;
        let q_size = if prefill { 2 } else { 3 };
        let batches: &[usize] = if prefill { &[batch_per_iter, 64] } else { &[1, 4, 64] };
        for &batch in batches {
            let site = if prefill { "attention.rs:281" } else { "attention.rs:252" };
            launches.push(Launch {
                name: format!(
                    "attention_{}_b{batch}",
                    if prefill { "prefill" } else { "decode" }
                ),
                site,
                chain: &["block_x", "grid_x", "grid_y", "smem", "call_in"],
                helpers: &[("grid_x", "self.num_kv_heads"), ("block_x", "2 * 128 + 128")],
                batch,
                inputs: vec![
                    ("attn_heads", d.heads.into()),
                    ("kv_heads", d.kv_heads.into()),
                    ("head_dim", d.head_dim.into()),
                    ("max_position_embeddings", d.max_pos.into()),
                    ("page_count", PAGE_CNT.into()),
                    ("dtype", dtype.into()),
                    ("prefill", prefill.into()),
                    ("bn", bn.into()),
                    ("query_rows", query_rows.into()),
                    ("batch_per_iter", batch_per_iter.into()),
                    ("q_size", q_size.into()),
                ],
                kernel: attention_kernel(&d, dtype, bn, query_rows, q_size, prefill),
                grid: [d.kv_heads, batch, 1],
                block: [384, 1, 1],
                smem: Some(attention_smem::<half::bf16>(prefill, bn, head_ratio, d.head_dim, q_size)),
                cluster: None,
                derivation: "head_ratio = attn_heads / kv_heads; decode uses (bn, query_rows) = (8, head_ratio), prefill the prefill_tiling(head_ratio) tile; batch_per_iter = query_rows / head_ratio; q_size is 2 for prefill and 3 for decode; smem is the copied block of attention.rs; the grid is (kv_heads, batch rows, 1) with 2 * 128 + 128 threads. The prefill launcher reports prefill_batch = Some(batch_per_iter).",
                anchors: vec![
                    A(ATTENTION, 112, 112, "let head_ratio = attn_heads / kv_heads;"),
                    A(ATTENTION, 117, 122, "let (bn, query_rows) = if prefill { prefill_tiling(head_ratio) } else { (8, head_ratio) }; let batch_per_iter = query_rows / head_ratio;"),
                    A(ATTENTION, 127, 127, "let q_size = if prefill { 2 } else { 3 };"),
                    A(ATTENTION, 165, 179, "let attn_tile = format!(\"SharedMemoryTile<{dtype}, {head_dim}, {bn}, Swizzle::None, Majority::MN>\");"),
                    A(ATTENTION, 266, 270, ".block_x(self.block_x()) .grid_x(self.grid_x()) .grid_y(batch_size) .smem(self.smem) .call_in(stream)?;"),
                    A(ATTENTION, 295, 299, ".block_x(self.block_x()) .grid_x(self.grid_x()) .grid_y(batch_size) .smem(self.smem) .call_in(stream)?;"),
                    A(ATTENTION, 305, 311, "fn grid_x(&self) -> usize { self.num_kv_heads } fn block_x(&self) -> usize { 2 * 128 + 128 }"),
                    A(ATTENTION, 319, 325, "fn smem(&self) -> Option<usize> { Some(self.smem) } fn prefill_batch(&self) -> Option<usize> { self.prefill.then_some(self.batch_per_iter) }"),
                ],
            });
        }
    }

    for &batch in &[1usize, 4, 64] {
        launches.push(Launch {
            name: format!("rmsnorm_b{batch}"),
            site: "rmsnorm.rs:67",
            chain: &["grid_x", "block_x", "call_in"],
            helpers: &[("block_x", "256")],
            batch,
            inputs: vec![("hidden_size", d.hidden.into())],
            kernel: format!("rmsnorm_reg<1, {}>", d.hidden),
            grid: [batch, 1, 1],
            block: [256, 1, 1],
            smem: None,
            cluster: None,
            derivation: "hidden_size <= 8192 selects the rmsnorm_reg<1, hidden_size> template; one block per batch row with 256 threads.",
            anchors: vec![
                A(RMSNORM, 21, 26, "let reg_cache = hidden_size <= 8192; let kernel_name = if reg_cache { format!(\"rmsnorm_reg<1, {hidden_size}>\") } else { format!(\"rmsnorm<1, {hidden_size}>\") };"),
                A(RMSNORM, 78, 79, ".grid_x(batch_sz) .block_x(self.block_x())"),
                A(RMSNORM, 87, 89, "fn block_x(&self) -> usize { 256 }"),
                A(RMSNORM_T, 29, 29, "rmsnorm: RMSNormKernelLauncher::new(cfg.hidden_size, cfg.rms_norm_eps),"),
            ],
        });
    }

    for &batch in &[1usize, 64] {
        launches.push(Launch {
            name: format!("gather_embeddings_b{batch}"),
            site: "gather_embeddings.rs:46",
            chain: &["grid_x", "block_x", "call_in"],
            helpers: &[("block_x", "1024")],
            batch,
            inputs: vec![
                ("hidden_size", d.hidden.into()),
                ("vocab_size", d.vocab.into()),
                ("count_frequencies", false.into()),
            ],
            kernel: format!("gather_embeddings<{dtype},{},{},{}>", d.hidden, d.vocab, false),
            grid: [batch, 1, 1],
            block: [1024, 1, 1],
            smem: None,
            cluster: None,
            derivation: "The name is gather_embeddings<type,hidden_size,vocab_size,count_frequencies>; count_frequencies is !cpu_output at the construction site, so the last template argument is true when output stays on the device. One block per batch row with 1024 threads.",
            anchors: vec![
                A(GATHER, 22, 22, "format!(\"gather_embeddings<{t},{hidden_size},{vocab_size},{count_frequencies}>\",)"),
                A(GATHER, 56, 57, ".grid_x(batch_sz) .block_x(self.block_x())"),
                A(GATHER, 63, 65, "fn block_x(&self) -> usize { 1024 }"),
                A(EMBEDDINGS, 29, 30, "let hidden_size = cfg.hidden_size; let vocab_size = cfg.vocab_size;"),
                A(LOADER, 157, 157, "EmbeddingPhaseBuilder::new(cfg, !cpu_output)"),
            ],
        });
    }

    for &batch in &[1usize, 64] {
        launches.push(Launch {
            name: format!("silu_b{batch}"),
            site: "silu.rs:58",
            chain: &["grid_x", "grid_y", "block_x", "call_in"],
            helpers: &[
                ("block_x", "256"),
                (
                    "col_tiles",
                    "let work = if self.intermediate_size.is_multiple_of(8) { self.intermediate_size / 8 } else { self.intermediate_size.div_ceil(2) }; work.div_ceil(self.block_x())",
                ),
            ],
            batch,
            inputs: vec![("intermediate_size", d.intermediate.into())],
            kernel: format!("silu<{}>", d.intermediate),
            grid: [batch, (d.intermediate / 8).div_ceil(256), 1],
            block: [256, 1, 1],
            smem: None,
            cluster: None,
            derivation: "The dense MLP passes its per-shard intermediate size; col_tiles is ceil((intermediate_size / 8) / 256) column tiles on grid_y, one row per grid_x block, 256 threads.",
            anchors: vec![
                A(SILU, 20, 20, "format!(\"silu<{intermediate_size}>\")"),
                A(SILU, 70, 73, ".grid_x(batch_sz) .grid_y(self.col_tiles()) .block_x(self.block_x()) .call_in(stream)?;"),
                A(SILU, 81, 94, "fn block_x(&self) -> usize { 256 }"),
                A(MLP, 104, 104, "let intermediate_size = full_intermediate / tp_shards;"),
                A(MLP, 115, 115, "silu: SiluKernelLauncher::new(intermediate_size),"),
            ],
        });
    }

    for &batch in &[1usize, 64] {
        launches.push(Launch {
            name: format!("rope_scatter_fused_b{batch}"),
            site: "rope_scatter.rs:123",
            chain: &["grid_y", "block_x", "call_in"],
            helpers: &[("block_x", "self.q_len.div_ceil(2).min(1024)")],
            batch,
            inputs: vec![
                ("head_dim", d.head_dim.into()),
                ("q_len", d.q_len.into()),
                ("kv_len", d.kv_len.into()),
                ("max_position_embeddings", d.max_pos.into()),
                ("with_norm", "false".into()),
                ("dtype", dtype.into()),
                ("chunked", "AttentionLayerConfig{0, 1024, 1}".into()),
            ],
            kernel: format!(
                "rope_scatter_fused<{},{},{},{},false,{dtype},AttentionLayerConfig{{0, {}, 1}}>",
                d.head_dim, d.q_len, d.kv_len, d.max_pos, PAGE_CNT
            ),
            grid: [1, batch, 1],
            block: [d.q_len.div_ceil(2).min(1024), 1, 1],
            smem: None,
            cluster: None,
            derivation: "The Llama 3 layer passes RopeStyle::Neox and KqNormStyle::None, so the fused kernel replaces the rope, scatter_key and scatter_value launches; with_norm is false. block_x is min(ceil(q_len / 2), 1024). AttentionKind::Full(page_count) formats as AttentionLayerConfig{chunk_size, page_count, page_aligment}.",
            anchors: vec![
                A(LLAMA3_LAYER, 60, 61, "RopeStyle::Neox, KqNormStyle::None,"),
                A(SELF_ATTN, 103, 104, "let q_len = attn_heads * head_dim; let kv_len = kv_heads * head_dim;"),
                A(SELF_ATTN, 146, 157, "let fused_rope_scatter = (rope_style != RopeStyle::None).then(|| { FusedRopeScatterKernelLauncher::new("),
                A(ROPE_SCATTER, 50, 53, "let (with_norm, rms_norm_eps) = match kq_norm { KqNormStyle::None => (\"false\", 0f32),"),
                A(ROPE_SCATTER, 55, 62, "let chunked = match attn_kind { AttentionKind::Full(cnt) => ChunkedAttentionConfig { chunk_size: 0, page_count: cnt, page_aligment: 1, }, AttentionKind::Chunked(c) => c, };"),
                A(ROPE_SCATTER, 64, 64, "let vtype = T::INFIRE_TYPE;"),
                A(
                    ROPE_SCATTER,
                    66,
                    68,
                    "\"rope_scatter_fused<{head_dim},{q_len},{kv_len},{max_position_embeddings},{with_norm},{vtype},{chunked}>\"",
                ),
                A(ROPE_SCATTER, 142, 144, ".grid_y(batch_sz) .block_x(self.block_x()) .call_in(stream)?;"),
                A(ROPE_SCATTER, 149, 151, "fn block_x(&self) -> usize { self.q_len.div_ceil(2).min(1024) }"),
                A(ATTENTION, 86, 94, "\"AttentionLayerConfig{{{}, {}, {}}}\", self.chunk_size, self.page_count, self.page_aligment"),
            ],
        });
    }

    let alloc_map_size = d.max_pos.div_ceil(TOKENS_PER_PAGE);
    for &batch in &[1usize, 64, 2048] {
        let grid_x = batch.div_ceil(1024);
        launches.push(Launch {
            name: format!("merge_params_b{batch}"),
            site: "merge_params.rs:36",
            chain: &["grid_x", "block_x", "cluster_x", "call_in"],
            helpers: &[
                ("grid_x", "batch_sz.div_ceil(1024)"),
                ("block_x", "batch_sz.div_ceil(self.grid_x(batch_sz))"),
            ],
            batch,
            inputs: vec![
                ("max_position_embeddings", d.max_pos.into()),
                ("alloc_map_size", alloc_map_size.into()),
                ("decode_rows", batch.into()),
            ],
            kernel: format!("merge_params<{alloc_map_size}>"),
            grid: [grid_x, 1, 1],
            block: [batch.div_ceil(grid_x), 1, 1],
            smem: None,
            // `cluster_x` drops a size of 1.
            cluster: (grid_x != 1).then_some(grid_x),
            derivation: "batch_sz is the number of decode rows; the grid is ceil(batch_sz / 1024) blocks of ceil(batch_sz / grid_x) threads, and the launch makes the whole grid one cluster. The launcher declares cluster_size 16 so that 16-block clusters are allowed.",
            anchors: vec![
                A(MERGE, 16, 22, "let alloc_map_size = max_position_embeddings.div_ceil(TOKENS_PER_PAGE); let kernel_name = format!(\"merge_params<{alloc_map_size}>\");"),
                A(MERGE, 49, 52, ".grid_x(self.grid_x(batch_sz)) .block_x(self.block_x(batch_sz)) .cluster_x(self.grid_x(batch_sz)) .call_in(stream)?;"),
                A(MERGE, 57, 63, "fn block_x(&self, batch_sz: usize) -> usize { batch_sz.div_ceil(self.grid_x(batch_sz)) } fn grid_x(&self, batch_sz: usize) -> usize { batch_sz.div_ceil(1024) }"),
                A(MERGE, 114, 116, "fn cluster_size(&self) -> Option<usize> { Some(16) }"),
                A(CUDA, 1487, 1487, "let merge_params = MergeParamsPhaseBuilder::new(cfg.max_position_embeddings);"),
            ],
        });
    }

    launches.push(Launch {
        name: "merge_params_prefill_b64".to_string(),
        site: "merge_params.rs:84",
        chain: &["grid_x", "block_x", "call_in"],
        helpers: &[],
        batch: 64,
        inputs: vec![
            ("max_position_embeddings", d.max_pos.into()),
            ("alloc_map_size", alloc_map_size.into()),
            ("prefill_rows", 64usize.into()),
        ],
        kernel: format!("merge_params_prefill<{alloc_map_size}>"),
        grid: [1, 1, 1],
        block: [1024, 1, 1],
        smem: None,
        cluster: None,
        derivation: "Prefill rows: one block of 1024 threads per 1024 rows.",
        anchors: vec![
            A(MERGE, 67, 73, "let alloc_map_size = max_position_embeddings.div_ceil(TOKENS_PER_PAGE); let kernel_name = format!(\"merge_params_prefill<{alloc_map_size}>\");"),
            A(MERGE, 95, 97, ".grid_x(batch_sz.div_ceil(1024)) .block_x(1024) .call_in(stream)?;"),
        ],
    });

    let mut entries = Vec::new();
    for launch in &launches {
        let site = sites
            .iter()
            .find(|s| s.id() == launch.site)
            .ok_or_else(|| crate::util::HarnessError(format!("curated site {} not found", launch.site)))?;
        let chain: Vec<&str> = site.chain.iter().map(|(m, _)| m.as_str()).collect();
        ensure!(
            chain == launch.chain,
            "{}: chain is {chain:?}, the curated entry lists {:?}",
            launch.site,
            launch.chain
        );
        let helpers = helpers_of(site, fns);
        for (name, body) in launch.helpers {
            let actual = helpers.get(*name).map(|s| normalise(s)).unwrap_or_default();
            let expected = normalise(body);
            ensure!(
                actual == expected,
                "{}: helper {name} is {actual:?}, the curated entry read {body:?}",
                launch.site
            );
        }
        let anchors: Vec<J> = launch.anchors.iter().map(|a| check_anchor(&sources, a)).collect::<Result<_>>()?;
        ensure!(
            launch.grid.iter().all(|&n| n >= 1)
                && (1..=1024).contains(&launch.block[0])
                && launch.smem.is_none_or(|s| s <= 232_448),
            "{}: impossible launch configuration {:?} {:?} {:?}",
            launch.site,
            launch.grid,
            launch.block,
            launch.smem
        );
        entries.push(obj! {
            "name" => launch.name.as_str(),
            "site" => site.id(),
            "site_file" => site.file.as_str(),
            "site_line" => site.line,
            "batch" => launch.batch,
            "inputs" => J::Obj(launch.inputs.iter().cloned().map(|(k, v)| (k.to_string(), v)).collect()),
            "kernel" => launch.kernel.as_str(),
            "grid" => launch.grid.to_vec(),
            "block" => launch.block.to_vec(),
            "smem" => launch.smem,
            "cluster_x" => launch.cluster,
            "args" => site.args.clone(),
            "chain" => site.chain.iter().map(|(m, a)| obj! {"method" => m.as_str(), "arg" => a.as_str()}).collect::<Vec<J>>(),
            "helpers" => J::Obj(helpers.iter().map(|(k, v)| (k.clone(), J::str(v.clone()))).collect()),
            "derivation" => launch.derivation,
            "anchors" => anchors,
        });
    }
    let entry_count = entries.len();

    let dispatch = matmul_dispatch(&sources)?;

    Ok(obj! {
        "schema" => "infire.golden.kernel_launch.curated/1",
        "provenance" => "documentation",
        "model" => obj! {
            "name" => "llama3.1_8b",
            "note" => "The dimensions are those of the reference's llama_3_mock_cfg. Tensor parallelism is 1. page_count is the KV page count of the example cache; the reference's test executor uses 1024 pages. Kernel names and tuples are independent of the layer index.",
            "dims" => obj! {
                "hidden_size" => d.hidden,
                "num_attention_heads" => d.heads,
                "num_key_value_heads" => d.kv_heads,
                "head_dim" => d.head_dim,
                "intermediate_size" => d.intermediate,
                "max_position_embeddings" => d.max_pos,
                "vocab_size" => d.vocab,
                "q_len" => d.q_len,
                "kv_len" => d.kv_len,
                "dtype" => dtype,
            },
            "anchors" => config_anchors.iter().map(|a| check_anchor(&sources, a)).collect::<Result<Vec<J>>>()?,
        },
        "conventions" => obj! {
            "batch" => "Rows of the submission the kernel is launched for: decode rows for the decode kernels, prefill rows for the prefill ones.",
            "grid" => "[x, y, z]; block is [x, 1, 1] because the builder only sets block_x.",
            "smem" => "null: the launch does not call smem(), so the builder default of 0 bytes applies. cluster_x: null: no cluster, i.e. cluster_x is absent or receives a size of 1, which the builder drops.",
            "args" => "The kernel argument expressions of the launch site, in order. Tensor arguments are device pointers; the leading & marks by-reference scalars.",
            "copies" => "attention.rs prefill_tiling and the shared-memory block are evaluated from verbatim copies in the harness; each copy is compared with the cited reference lines on every run.",
        },
        "copies" => copies,
        "launches" => entries,
        "matmul_dispatch" => dispatch,
        "counts" => obj! { "launches" => entry_count },
    })
}

/// The text between the copy markers of the harness file must equal the
/// reference lines.
fn check_copy(sources: &Sources, file: &'static str, first: usize, last: usize, marker: &str) -> Result<J> {
    let reference = sources.lines(file)?;
    let want = normalise(&reference[first - 1..last].join("\n"));
    let harness = include_str!("../reference/attention.rs");
    let begin = format!("// COPY BEGIN: {marker}");
    let end = format!("// COPY END: {marker}");
    let start = harness.find(&begin).ok_or_else(|| crate::util::HarnessError(format!("{marker}: begin marker missing")))?
        + harness[harness.find(&begin).unwrap()..].find('\n').unwrap()
        + 1;
    let stop = start + harness[start..].find(&end).ok_or_else(|| crate::util::HarnessError(format!("{marker}: end marker missing")))?;
    let got = normalise(&harness[start..stop]);
    // The smem copy is wrapped in a function; only the block is verbatim.
    let got = match got.find("letsmem={") {
        Some(at) => {
            let end = got[at..].rfind("};").ok_or_else(|| crate::util::HarnessError(format!("{marker}: block end missing")))? + at + 2;
            got[at..end].to_string()
        }
        None => got,
    };
    ensure!(
        got == want,
        "{file}:{first}-{last} differs from the harness copy {marker}"
    );
    Ok(obj! {"source" => file, "lines" => format!("{first}-{last}"), "copy" => "reference/harness/src/reference/attention.rs", "marker" => marker})
}

fn normalise(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

fn attention_kernel(d: &Dims, dtype: &str, bn: usize, query_rows: usize, q_size: usize, prefill: bool) -> String {
    let chunked = format!("AttentionLayerConfig{{{}, {}, {}}}", 0, PAGE_CNT, 1);
    let attn_tile = format!("SharedMemoryTile<{dtype}, {}, {bn}, Swizzle::None, Majority::MN>", d.head_dim);
    let query_base_tile = format!("SharedMemoryTile<{dtype}, 64, 1, Swizzle::Swizzle128B, Majority::K>");
    let query_tile = format!("StackedTile<{query_base_tile}, {query_rows}, true>");
    let key_tile = format!("SharedMemoryTile<{dtype}, 64, 64, Swizzle::Swizzle128B, Majority::K>");
    let value_tile = format!("SharedMemoryTile<{dtype}, 64, 64, Swizzle::Swizzle128B, Majority::MN>");
    format!(
        "flash_attention<{attn_tile}, {query_tile}, {key_tile}, {value_tile}, {}, {}, {}, {}, {}, {}, 64, 64, {prefill}, {chunked}>",
        d.heads, d.kv_heads, d.head_dim, d.max_pos, bn, q_size
    )
}

/// `CudaKernels::do_matmul` dispatches to the dense decode GEMV under a
/// fixed predicate; the table shows which synthetic shapes take it.
fn matmul_dispatch(sources: &Sources) -> Result<J> {
    let anchors = [
        A(KERNELS_MOD, 283, 289, "let k = a.shape()[1]; let n = b.shape()[0]; assert_eq!(b.shape()[1], k); let a_ld = a.stride()[0]; let b_ld = b.stride()[0]; let c_ld = r.stride()[0];"),
        A(KERNELS_MOD, 296, 304, "if !add && batch_sz > 0 && batch_sz <= 2 && n <= 3072 && k.is_multiple_of(8) && a_ld.is_multiple_of(8) && c_ld.is_multiple_of(8) && b_ld == k {"),
        A(GEMV, 67, 73, "let kvec = k / 8; let block_x = kvec.clamp(32, 256).next_multiple_of(32); gpu_call .grid_x(n) .grid_y(rows) .block_x(block_x) .call_in(stream)?;"),
    ];
    let anchors: Vec<J> = anchors.iter().map(|a| check_anchor(sources, a)).collect::<Result<_>>()?;
    // (batch, n, k, add, contiguous): n is the output columns, k the input
    // columns of the weight [n, k].
    let shapes: [(usize, usize, usize, bool, bool); 6] = [
        (1, 1536, 1536, false, true),
        (2, 3072, 512, false, true),
        (3, 1536, 1536, false, true),
        (1, 4096, 4096, false, true),
        (1, 1536, 1536, true, true),
        (1, 1536, 1532, false, true),
    ];
    let rows = shapes
        .iter()
        .map(|&(batch, n, k, add, contiguous)| {
            let taken = !add && (1..=2).contains(&batch) && n <= 3072 && k % 8 == 0 && contiguous;
            let block_x = (k / 8).clamp(32, 256).next_multiple_of(32);
            obj! {
                "batch" => batch,
                "n" => n,
                "k" => k,
                "add" => add,
                "contiguous" => contiguous,
                "path" => if taken { "gemv_decode_bf16" } else { "cublaslt" },
                "gemv" => if taken { Some(obj! {"kernel" => "gemv_decode_bf16", "grid" => vec![n, batch, 1usize], "block" => vec![block_x, 1usize, 1usize]}) } else { None },
            }
        })
        .collect::<Vec<J>>();
    Ok(obj! {
        "note" => "do_matmul takes the dense decode GEMV only when every predicate holds; otherwise the product goes to cuBLASLt. a_ld, b_ld and c_ld are the leading strides of a, b and the result; contiguous marks b_ld == k and the other strides multiples of 8. The shapes are synthetic: they exercise each term of the predicate.",
        "anchors" => anchors,
        "shapes" => rows,
    })
}
