//! Contiguous f32 products on Apple CPUs with 512-bit SME2.
//! Each 16 × 64 tile uses all four 16 × 16 single-precision ZA accumulators.
use core::{
    arch::asm,
    ffi::{c_char, c_int, c_void, CStr},
    ptr,
};
use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        OnceLock,
    },
};

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> c_int;

    fn dispatch_apply_f(
        iterations: usize,
        queue: *mut c_void,
        context: *const c_void,
        work: unsafe extern "C" fn(*const c_void, usize),
    );
}

fn available() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let supports = |key: &CStr, expected: u32| {
            let mut value = 0u32;
            let mut len = size_of_val(&value);
            // SAFETY: sysctlbyname receives a C string, a writable u32 with
            // matching byte count and a null replacement value (read only).
            let status = unsafe {
                sysctlbyname(
                    key.as_ptr(),
                    ptr::from_mut(&mut value).cast(),
                    &mut len,
                    ptr::null_mut(),
                    0,
                )
            };
            status == 0 && len == size_of_val(&value) && value == expected
        };
        supports(c"hw.optional.arm.FEAT_SME", 1)
            && supports(c"hw.optional.arm.FEAT_SME2", 1)
            && supports(c"hw.optional.arm.SME_F32F32", 1)
            && supports(c"hw.optional.arm.sme_max_svl_b", 64)
    })
}

struct Job<'a> {
    a: &'a [f32],
    b: &'a [f32],
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
    rows: usize,
    next: AtomicUsize,
    incompatible_worker: AtomicBool,
}

pub(super) fn product(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Option<Vec<f32>> {
    // The assembly consumes only complete tiles and nonempty depth panels.
    // Let the general kernel handle tails, strided operands and tiny products.
    let size = m.checked_mul(n)?;
    let work = size.saturating_mul(k);
    if work < 512 * 1024
        || !m.is_multiple_of(16)
        || !k.is_multiple_of(16)
        || !n.is_multiple_of(64)
        || !available()
    {
        return None;
    }
    assert_eq!(m.checked_mul(k), Some(a.len()));
    assert_eq!(k.checked_mul(n), Some(b.len()));

    let mut values = Vec::with_capacity(size);
    let rows = if work < 32 * 1024 * 1024 {
        m
    } else if k > 1024 {
        64
    } else if work < 256 * 1024 * 1024 {
        32
    } else {
        16
    };
    let mut workers = m.div_ceil(rows);
    if workers > 1 {
        // Medium products benefit from fewer concurrent users of the shared
        // matrix units. Larger products also benefit from more memory bandwidth.
        let max = if work < 256 * 1024 * 1024 { 5 } else { 12 };
        static LIMIT: OnceLock<usize> = OnceLock::new();
        let limit = LIMIT.get_or_init(|| {
            std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n| n > 0)
                .unwrap_or(usize::MAX)
        });
        workers = workers.min(max).min(*limit);
    }
    let job = Job {
        a,
        b,
        out: values.as_mut_ptr(),
        m,
        k,
        n,
        rows,
        next: AtomicUsize::new(0),
        incompatible_worker: AtomicBool::new(false),
    };
    // SAFETY: dispatch_apply_f calls run synchronously once per index. The
    // context and both input slices live until every worker has completed.
    // Workers claim disjoint row intervals through next. The last interval
    // is still a multiple of 16. No output aliases exist during this call.
    unsafe {
        let context = ptr::from_ref(&job).cast();
        if workers == 1 {
            run(context, 0);
        } else {
            dispatch_apply_f(workers, ptr::null_mut(), context, run);
        }
        // A system with heterogeneous streaming vector lengths cannot
        // use the fixed-width kernel. Discard any partially written values.
        if job.incompatible_worker.load(Ordering::Acquire) {
            return None;
        }
        // Each output element was written on the first depth panel before
        // any subsequent panel read it. Every bit pattern is a valid f32.
        values.set_len(size);
    }
    Some(values)
}

/// Requires a live Job whose output is disjoint from both inputs.
unsafe extern "C" fn run(context: *const c_void, _: usize) {
    // SAFETY: product provides a live pointer to this exact type.
    let job = unsafe { &*context.cast::<Job<'_>>() };
    let mut row = job.next.fetch_add(job.rows, Ordering::Relaxed);
    if row >= job.m {
        return;
    }
    let (k, n) = (job.k, job.n);
    // Shorten the depth panels of large matrices to keep the active RHS in cache.
    let block = if k <= 1024 { k } else { 384 };

    // Confirm this thread's active streaming vector length before using fixed
    // strides. The system-wide capability check above gates the instruction.
    let svl: usize;
    // SAFETY: the CPU and OS advertise SME. RDSVL reads no memory.
    unsafe {
        asm!(".arch_extension sme", "rdsvl {}, #1", out(reg) svl, options(nostack, nomem, preserves_flags));
    }
    if svl != 64 {
        job.incompatible_worker.store(true, Ordering::Release);
        return;
    }

    // Reserve up to 64 KiB per participating thread. Every panel overwrites
    // the scratch space before reading it, including after switching models.
    thread_local! {
        static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }
    SCRATCH.with_borrow_mut(|packed| {
        packed.reserve_exact(16 * block);
        while row < job.m {
            let rows = job.rows.min(job.m - row);
            for start in (0..k).step_by(block) {
                let depth = block.min(k - start);
                // SAFETY: M and K are multiples of 16, N a multiple of 64. Matrix
                // strides are bytes. Every 16x16 A block fits the assigned stripe
                // and every 1x64 B row fits B. The 16*depth packed scratch floats
                // are written in full before reading. Each store targets 16 rows
                // and 64 columns in this worker's exclusive output stripe.
                // SMSTART/SMSTOP clear vector state, including the callee-saved
                // registers. The extra outputs cover those in addition to the C ABI.
                unsafe {
                    asm!(
                        r"
                        .arch_extension sme2
                        smstart
                        ptrue p0.s
                        ptrue pn8.s
                    20:

                        // Transpose 16 rows of A into depth x 16 packed floats.
                        mov x8, x0
                        mov x9, x3
                        mov x10, x5
                    2:
                        mov x11, x8
                        mov w12, #0
                        .rept 16
                            ld1w {{za0h.s[w12,0]}},p0/z,[x11]
                            add x11,x11,x7
                            add w12,w12,#1
                        .endr
                        mov w12,#0
                        mova {{z0.s-z3.s}},za0v.s[w12,0:3]
                        add w12,w12,#4
                        mova {{z4.s-z7.s}},za0v.s[w12,0:3]
                        add w12,w12,#4
                        mova {{z16.s-z19.s}},za0v.s[w12,0:3]
                        add w12,w12,#4
                        mova {{z20.s-z23.s}},za0v.s[w12,0:3]
                        st1w {{z0.s-z3.s}},pn8,[x9]
                        st1w {{z4.s-z7.s}},pn8,[x9,#4,mul vl]
                        st1w {{z16.s-z19.s}},pn8,[x9,#8,mul vl]
                        st1w {{z20.s-z23.s}},pn8,[x9,#12,mul vl]
                        add x9,x9,#1024
                        add x8,x8,#64
                        subs x10,x10,#16
                        b.ne 2b

                        // Each 64-column block reads the packed A panel and strided B.
                        mov x8,#0
                    5:
                        mov x9, x3
                        add x10, x1, x8
                        mov x11, x5

                        // On subsequent depth panels, seed ZA from the previous result.
                        cbz x17, 9f
                        mov w12,#0
                        add x13,x2,x8
                        add x14,x13,#128
                        add x15,x13,#64
                        add x16,x14,#64
                    8:
                        .rept 4
                            ld1w {{za0h.s[w12,0]}},p0/z,[x13]
                            ld1w {{za1h.s[w12,0]}},p0/z,[x15]
                            ld1w {{za2h.s[w12,0]}},p0/z,[x14]
                            ld1w {{za3h.s[w12,0]}},p0/z,[x16]
                            add w12,w12,#1
                            add x13,x13,x6
                            add x14,x14,x6
                            add x15,x15,x6
                            add x16,x16,x6
                        .endr
                        cmp w12,#16
                        b.ne 8b
                        b 6f
                    9:
                        zero {{za}}
                    6:

                        // Four depth steps per loop. Share each A column across
                        // four adjacent 16-column blocks of B.
                        ld1w {{z0.s-z3.s}},pn8/z,[x9]
                        add x9,x9,#256
                        ld1w {{z4.s-z7.s}},pn8/z,[x10]
                        add x10,x10,x6
                        ld1w {{z8.s-z11.s}},pn8/z,[x10]
                        add x10,x10,x6
                        ld1w {{z12.s-z15.s}},pn8/z,[x10]
                        add x10,x10,x6
                        ld1w {{z16.s-z19.s}},pn8/z,[x10]
                        add x10,x10,x6
                        fmopa za0.s,p0/m,p0/m,z0.s,z4.s
                        fmopa za1.s,p0/m,p0/m,z0.s,z5.s
                        fmopa za2.s,p0/m,p0/m,z0.s,z6.s
                        fmopa za3.s,p0/m,p0/m,z0.s,z7.s
                        fmopa za0.s,p0/m,p0/m,z1.s,z8.s
                        fmopa za1.s,p0/m,p0/m,z1.s,z9.s
                        fmopa za2.s,p0/m,p0/m,z1.s,z10.s
                        fmopa za3.s,p0/m,p0/m,z1.s,z11.s
                        fmopa za0.s,p0/m,p0/m,z2.s,z12.s
                        fmopa za1.s,p0/m,p0/m,z2.s,z13.s
                        fmopa za2.s,p0/m,p0/m,z2.s,z14.s
                        fmopa za3.s,p0/m,p0/m,z2.s,z15.s
                        fmopa za0.s,p0/m,p0/m,z3.s,z16.s
                        fmopa za1.s,p0/m,p0/m,z3.s,z17.s
                        fmopa za2.s,p0/m,p0/m,z3.s,z18.s
                        fmopa za3.s,p0/m,p0/m,z3.s,z19.s
                        subs x11,x11,#4
                        b.ne 6b

                        // Write each accumulator to its final columns.
                        mov w12,#0
                        add x13,x2,x8
                        .rept 4
                            mova {{z0.s-z3.s}},za0h.s[w12,0:3]
                            mova {{z4.s-z7.s}},za1h.s[w12,0:3]
                            mova {{z8.s-z11.s}},za2h.s[w12,0:3]
                            mova {{z12.s-z15.s}},za3h.s[w12,0:3]
                            st1w {{z0.s,z4.s,z8.s,z12.s}},pn8,[x13]
                            add x13,x13,x6
                            st1w {{z1.s,z5.s,z9.s,z13.s}},pn8,[x13]
                            add x13,x13,x6
                            st1w {{z2.s,z6.s,z10.s,z14.s}},pn8,[x13]
                            add x13,x13,x6
                            st1w {{z3.s,z7.s,z11.s,z15.s}},pn8,[x13]
                            add x13,x13,x6
                            add w12,w12,#4
                        .endr
                        add x8,x8,#256
                        cmp x8,x6
                        b.ne 5b
                        add x0,x0,x7,lsl #4
                        add x2,x2,x6,lsl #4
                        subs x4,x4,#16
                        b.ne 20b
                        smstop
                    ",
                        inlateout("x0") job.a.as_ptr().add(row * k + start) => _,
                        in("x1") job.b.as_ptr().add(start * n),
                        inlateout("x2") job.out.add(row * n) => _,
                        in("x3") packed.as_mut_ptr(),
                        inlateout("x4") rows => _,
                        in("x5") depth,
                        in("x6") n * size_of::<f32>(),
                        in("x7") k * size_of::<f32>(),
                        in("x17") start,
                        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                        clobber_abi("C"),
                        options(nostack)
                    );
                }
            }
            row = job.next.fetch_add(job.rows, Ordering::Relaxed);
        }
    });
}
