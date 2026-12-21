use jni::objects::{JByteBuffer, JClass};
use jni::sys::{jboolean, jint, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const MAX_CHUNKS_PER_BATCH: usize = 8;
const BATCH_WINDOW: Duration = Duration::from_micros(1000);

pub struct ChunkJob {
    pub in_ptr: *const u8,
    pub in_len: usize,
    pub out_ptr: *mut u8,
    pub out_len: usize,
    pub done: Arc<(Mutex<Option<bool>>, Condvar)>,
}

unsafe impl Send for ChunkJob {}

pub struct MicroBatcher {
    queue: Mutex<Vec<ChunkJob>>,
    notify: Condvar,
}

impl MicroBatcher {
    pub fn new() -> Arc<Self> {
        let batcher = Arc::new(Self {
            queue: Mutex::new(Vec::with_capacity(MAX_CHUNKS_PER_BATCH)),
            notify: Condvar::new(),
        });

        let worker_ref = Arc::clone(&batcher);
        std::thread::Builder::new()
            .name("rust-gpu-batch-dispatcher".into())
            .spawn(move || worker_ref.dispatch_loop())
            .expect("Failed to spawn GPU batch dispatcher thread");

        batcher
    }

    pub fn submit_and_wait(&self, job: ChunkJob) -> bool {
        let done_signal = Arc::clone(&job.done);
        {
            let mut q = self.queue.lock().unwrap();
            q.push(job);
            if q.len() >= MAX_CHUNKS_PER_BATCH {
                self.notify.notify_one();
            }
        }

        let (lock, cvar) = &*done_signal;
        let mut status = lock.lock().unwrap();
        while status.is_none() {
            status = cvar.wait(status).unwrap();
        }
        status.unwrap_or(false)
    }

    fn dispatch_loop(&self) {
        loop {
            let batch: Vec<ChunkJob> = {
                let mut q = self.queue.lock().unwrap();
                while q.is_empty() {
                    q = self.notify.wait(q).unwrap();
                }

                let deadline = Instant::now() + BATCH_WINDOW;
                while q.len() < MAX_CHUNKS_PER_BATCH {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (guard, timeout) = self.notify.wait_timeout(q, deadline - now).unwrap();
                    q = guard;
                    if timeout.timed_out() {
                        break;
                    }
                }

                q.drain(..).collect()
            };

            let ok = crate::execute_chunk_batch(&batch);

            for job in batch {
                let (lock, cvar) = &*job.done;
                let mut status = lock.lock().unwrap();
                *status = Some(ok);
                cvar.notify_one();
            }
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_gotjisan_rustgpu_NativeBridge_dispatchChunkZeroCopy<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    in_buf: JByteBuffer<'local>,
    in_len: jint,
    out_buf: JByteBuffer<'local>,
    out_len: jint,
) -> jboolean {
    let Ok(in_ptr) = env.get_direct_buffer_address(&in_buf) else {
        return JNI_FALSE;
    };
    let Ok(out_ptr) = env.get_direct_buffer_address(&out_buf) else {
        return JNI_FALSE;
    };

    if in_len <= 0 || out_len <= 0 {
        return JNI_FALSE;
    }

    let job = ChunkJob {
        in_ptr,
        in_len: in_len as usize,
        out_ptr,
        out_len: out_len as usize,
        done: Arc::new((Mutex::new(None), Condvar::new())),
    };

    let success = crate::get_batcher().submit_and_wait(job);
    if success { JNI_TRUE } else { JNI_FALSE }
}