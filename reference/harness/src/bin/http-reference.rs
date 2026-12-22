//! CPU HTTP oracle using the pinned service, batcher and page manager.
use hyper::server::conn::http1;
use hyper_util::rt::TokioIo;
use infire::{
    BatchInstruction, KVCachePage, KVCacheSlot, KVPageManager, ModelExecutor, TOKENS_PER_PAGE,
};
use infire_model_bundle::ModelType;
use infire_server::{batcher::Batcher, schema::ChatTemplate, service::InfireService};
use std::{path::PathBuf, sync::Arc};
use tokenizers::Tokenizer;
use tokio::{net::TcpListener, sync::mpsc};

// Mirror the PP1 FakeExecutor used by openinfer_server --fake-executor.
// The fake samples 0..4 then EOS. Continue rows refer to the previous batch.
struct FakeExecutor {
    pages: KVPageManager,
    cursors: Vec<u32>,
    previous: Vec<Option<u16>>,
    pending: Vec<u32>,
}

impl ModelExecutor for FakeExecutor {
    fn retire_pending_result(&mut self, dst: &mut [u32]) -> infire::Result<Option<usize>> {
        let extent = self.pending.len();
        dst[..extent].copy_from_slice(&self.pending);
        self.pending.clear();
        Ok(Some(extent))
    }

    fn do_forward(
        &mut self,
        batch: &[BatchInstruction],
        _retired: &mut [u32],
    ) -> infire::Result<usize> {
        let mut slots = Vec::with_capacity(batch.len());
        for (row, instruction) in batch.iter().enumerate() {
            let slot = match instruction {
                BatchInstruction::Token { prefill: false, cache_slot, .. } => Some(*cache_slot),
                BatchInstruction::Token { .. } => None,
                BatchInstruction::Continue { slot, .. } => self.previous[*slot as usize],
            };
            slots.push(slot);
            if let Some(index) = slot {
                let cursor = &mut self.cursors[index as usize];
                self.pending.resize(row + 1, 0);
                self.pending[row] = if *cursor < 5 { *cursor } else { 99 };
                *cursor += 1;
            }
        }
        self.previous = slots;
        Ok(0)
    }

    fn reserve_slot(&mut self) -> Option<KVCacheSlot> {
        let slot = self.pages.reserve_slot()?;
        self.cursors[slot.slot() as usize] = 0;
        Some(slot)
    }

    fn reserve_page(&mut self, _position: usize) -> Option<KVCachePage> {
        self.pages.reserve_page_with_alignment(1)
    }

    fn pages_required(&self, _position: usize, remaining: usize) -> usize {
        remaining.div_ceil(TOKENS_PER_PAGE)
    }

    fn availabe_pages(&self) -> usize {
        self.pages.pages_avalable()
    }

    fn total_pages(&self) -> usize {
        self.pages.total_pages()
    }

    fn is_eos(&self, token: u32) -> bool {
        token == 99
    }

    fn max_task_pages(&self) -> usize {
        2048
    }

    fn max_task_tokens(&self) -> usize {
        131072
    }

    fn max_batch_sz(&self) -> usize {
        4096
    }

    fn pipeline_depth(&self) -> usize {
        1
    }
}

#[tokio::main(flavor = "multi_thread", worker_threads = 8)]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let bundle = PathBuf::from(std::env::args_os().nth(1).expect("mock bundle path"));
    let mut tokenizer = Tokenizer::from_file(bundle.join("tokenizer.json"))?;
    tokenizer.set_encode_special_tokens(false);
    let raw = Arc::new(tokenizer.clone());
    tokenizer.set_encode_special_tokens(true);
    let decoder = Arc::new(tokenizer);
    let template = Arc::new(ChatTemplate::new(
        "{{ messages[0].content }}".into(),
        String::new(),
        ModelType::Llama,
    )?);
    let (sender, mut tasks) = mpsc::channel(256);
    std::thread::spawn(move || {
        let executor = FakeExecutor {
            pages: KVPageManager::new(512, 2048),
            cursors: vec![0; 512],
            previous: Vec::new(),
            pending: Vec::new(),
        };
        let mut batcher = Batcher::new(Box::new(executor), false);
        loop {
            batcher.forward(&mut tasks).expect("reference batcher");
        }
    });
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    println!("Listening on {}", listener.local_addr()?);
    loop {
        let (socket, _) = listener.accept().await?;
        socket.set_nodelay(true)?;
        let service = InfireService::new(
            decoder.clone(),
            raw.clone(),
            template.clone(),
            sender.clone(),
            Some(32),
        );
        tokio::spawn(async move {
            if let Err(error) = http1::Builder::new()
                .serve_connection(TokioIo::new(socket), service)
                .await
            {
                eprintln!("{error}");
            }
        });
    }
}
