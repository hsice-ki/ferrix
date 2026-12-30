//! One decode token as a CUDA graph. The 377 launches of `forward(t = 1)` are captured once and replayed, which removes the
//! idle time between dependent launches (about 0.3 ms of a 12.3 ms token on the 2B model). Only a few kernel arguments change
//! from token to token (the position, the context length and the split count); they are patched on the instantiated graph
//! before each replay, so every kernel runs with the same arguments as in the plain launch path and the output is identical.
use crate::gpu::R;
use cudarc::driver::{sys, CudaGraph, CudaStream};
use std::ffi::c_void;
use std::sync::Arc;

/// Which kernel a captured node is, and so which of its arguments change per token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// rope(x, heads, pos0, inv_freq, rot)
    Rope,
    /// kv_store(k, v, kc, vc, pos0, maxlen, kvheads)
    KvStore,
    /// attn(q, kc, vc, att, pos0, maxlen, heads, kvheads, scale): dynamic shared memory = 4 bytes per key
    Attn,
    /// attn_dec_part(q, kc, vc, part, ctx, maxlen, splits, scale, per): grid x = splits
    DecPart,
    /// attn_dec_merge(part, att, splits)
    DecMerge,
}

struct Node {
    node: sys::CUgraphNode,
    kind: Kind,
    params: sys::CUDA_KERNEL_NODE_PARAMS,
    /// the argument pointers of the captured launch (they point into storage owned by the graph)
    args: Vec<*mut c_void>,
}

pub struct DecodeGraph {
    graph: CudaGraph,
    nodes: Vec<Node>,
    /// kernel launches the graph replays per token (for the launch counter)
    pub launches: u64,
}

// SAFETY: the pointers are handles of the driver and argument storage that the graph owns; both may be used from any thread
unsafe impl Send for DecodeGraph {}

fn ck(r: sys::CUresult, what: &str) -> R {
    if r == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(format!("{what}: {r:?}").into()) }
}

fn nargs(k: Kind) -> usize {
    match k { Kind::Rope => 5, Kind::KvStore => 7, Kind::Attn => 9, Kind::DecPart => 9, Kind::DecMerge => 3 }
}

fn record(stream: &Arc<CudaStream>, body: impl FnOnce() -> R<u64>) -> R<(CudaGraph, u64)> {
    stream.synchronize()?;
    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let launches = body();
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0))?;
    let launches = launches?;
    Ok((graph.ok_or("decode graph: capture produced no graph")?, launches))
}

/// Function handles of the kernels whose arguments change per token.
pub struct Kernels { pub rope: sys::CUfunction, pub kv_store: sys::CUfunction, pub attn: sys::CUfunction, pub dec_part: sys::CUfunction, pub dec_merge: sys::CUfunction }

impl DecodeGraph {
    /// Capture one decode token. `body` launches the token on `stream` and returns how many launches it made;
    /// `attn_layers` is the number of full-attention layers and `long` selects the split-KV attention topology.
    pub fn capture(stream: &Arc<CudaStream>, k: &Kernels, attn_layers: usize, long: bool, body: impl FnOnce() -> R<u64>) -> R<Self> {
        let (graph, launches) = record(stream, body)?;
        let al = attn_layers;
        let (plain, split) = if long { (0, al) } else { (al, 0) };
        let funcs = [(Kind::Rope, k.rope), (Kind::KvStore, k.kv_store), (Kind::Attn, k.attn), (Kind::DecPart, k.dec_part), (Kind::DecMerge, k.dec_merge)];
        let expect = [(Kind::Rope, 2 * al), (Kind::KvStore, al), (Kind::Attn, plain), (Kind::DecPart, split), (Kind::DecMerge, split)];
        Self::new(graph, &funcs, &expect, launches)
    }

    /// Capture a step whose launches never change (the batched decode reads its positions from device memory); `replay` runs it.
    pub fn fixed(stream: &Arc<CudaStream>, body: impl FnOnce() -> R<u64>) -> R<Self> {
        let (graph, launches) = record(stream, body)?;
        Ok(Self { graph, nodes: Vec::new(), launches })
    }

    pub fn replay(&mut self) -> R {
        self.graph.launch()?;
        Ok(())
    }

    /// Index the kernel nodes of a captured graph. `funcs` maps each patched kernel to its function handle;
    /// `expect` is how many nodes of each kind the model must produce (a mismatch means a launch changed and the patching is stale).
    fn new(graph: CudaGraph, funcs: &[(Kind, sys::CUfunction)], expect: &[(Kind, usize)], launches: u64) -> R<Self> {
        let g = graph.cu_graph();
        let mut n = 0usize;
        ck(unsafe { sys::cuGraphGetNodes(g, std::ptr::null_mut(), &mut n) }, "cuGraphGetNodes (count)")?;
        let mut all = vec![std::ptr::null_mut(); n];
        ck(unsafe { sys::cuGraphGetNodes(g, all.as_mut_ptr(), &mut n) }, "cuGraphGetNodes")?;
        let mut nodes = Vec::new();
        for &node in &all[..n] {
            let mut ty = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL;
            ck(unsafe { sys::cuGraphNodeGetType(node, &mut ty) }, "cuGraphNodeGetType")?;
            if ty != sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL { continue; }
            let mut p: sys::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
            ck(unsafe { sys::cuGraphKernelNodeGetParams_v2(node, &mut p) }, "cuGraphKernelNodeGetParams")?;
            let Some(&(kind, _)) = funcs.iter().find(|(_, f)| *f == p.func) else { continue };
            let args = (0..nargs(kind)).map(|i| unsafe { *p.kernelParams.add(i) }).collect();
            nodes.push(Node { node, kind, params: p, args });
        }
        for &(kind, want) in expect {
            let got = nodes.iter().filter(|x| x.kind == kind).count();
            if got != want { return Err(format!("decode graph: {got} {kind:?} nodes, expected {want}").into()); }
        }
        Ok(Self { graph, nodes, launches })
    }

    /// Patch the per-token arguments (`pos` = place of the token in the text, `turn` = its position, `ctx` = keys it attends over = pos + 1, `splits` = decode
    /// attention splits, 0 when the plain attention kernel runs) and replay the graph.
    pub fn run(&mut self, pos: usize, mut turn: i32, ctx: usize, splits: usize) -> R {
        let (mut p0, mut ctxi, mut sp) = (pos as i32, ctx as i32, splits as i32);
        let exec = self.graph.cu_graph_exec();
        for n in &self.nodes {
            let mut args = n.args.clone();
            let mut p = n.params;
            match n.kind {
                Kind::Rope => args[2] = &mut turn as *mut i32 as *mut c_void,
                Kind::KvStore => args[4] = &mut p0 as *mut i32 as *mut c_void,
                Kind::Attn => { args[4] = &mut p0 as *mut i32 as *mut c_void; p.sharedMemBytes = (ctx * 4) as u32; }
                Kind::DecPart => { args[4] = &mut ctxi as *mut i32 as *mut c_void; args[6] = &mut sp as *mut i32 as *mut c_void; p.gridDimX = splits as u32; }
                Kind::DecMerge => args[2] = &mut sp as *mut i32 as *mut c_void,
            }
            p.kernelParams = args.as_mut_ptr();
            ck(unsafe { sys::cuGraphExecKernelNodeSetParams_v2(exec, n.node, &p) }, "cuGraphExecKernelNodeSetParams")?;
        }
        self.graph.launch()?;
        Ok(())
    }
}
