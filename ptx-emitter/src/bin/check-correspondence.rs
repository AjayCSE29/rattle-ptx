// Independent correspondence checker: parse the emitted PTX back into a
// canonical instruction list and compare it 1-to-1 (opcode, operands,
// state-space) against the `compile-ir` specification mirrored here.
//
//   check-correspondence            # positive: emitted PTX must match
//   check-correspondence --negative # mutate the parsed list; must be caught

use ptx_emitter::{compile_ir, fma_kernel_ir, KernelIR};

#[derive(Debug, Clone, PartialEq, Eq)]
enum Ins {
    MovU32(String, String),
    CvtU64U32(String, String),
    MadWideU32(String, String, String, String),
    LdParamU64(String, String),
    LdParamF32(String, String),
    ShlB64(String, String, u32),
    AddU64(String, String, String),
    SetpGeU64(String, String, String),
    BraIf(String, String),
    LdGlobalF32(String, String),
    FmaF32(String, String, String, String),
    StGlobalF32(String, String),
    Ret,
}

fn expected(ir: &KernelIR) -> Vec<Ins> {
    let r = &ir.regs;
    let r64 = |i: usize| format!("%r64_{i}");
    let f = |i: usize| format!("%f_{i}");
    let p = |i: usize| format!("%p_{i}");
    let prm = |i: usize| format!("[{}]", ir.params[i].name);
    vec![
        Ins::MovU32("%r_tid".into(), "%tid.x".into()),
        Ins::MovU32("%r_ctaid".into(), "%ctaid.x".into()),
        Ins::MovU32("%r_ntid".into(), "%ntid.x".into()),
        Ins::CvtU64U32(r64(r.tid), "%r_tid".into()),
        Ins::MadWideU32(r64(r.gid), "%r_ctaid".into(), "%r_ntid".into(), r64(r.tid)),
        Ins::LdParamU64(r64(r.base), prm(ir.base_param)),
        Ins::LdParamU64(r64(r.len), prm(ir.len_param)),
        Ins::LdParamF32(f(r.falpha), prm(ir.alpha_param)),
        Ins::ShlB64(r64(r.off), r64(r.gid), 2),
        Ins::AddU64(r64(r.addr), r64(r.base), r64(r.off)),
        Ins::SetpGeU64(p(r.pguard), r64(r.gid), r64(r.len)),
        Ins::BraIf(p(r.pguard), "skip0".into()),
        Ins::LdGlobalF32(f(r.fval), format!("[{}]", r64(r.addr))),
        Ins::FmaF32(f(r.fres), f(r.fval), f(r.falpha), f(r.falpha)),
        Ins::StGlobalF32(format!("[{}]", r64(r.addr)), f(r.fres)),
        Ins::Ret,
    ]
}

fn parse_ptx(text: &str) -> Result<Vec<Ins>, String> {
    let mut out = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() || line == "{" || line == "}" || line == ")" || line == "(" || line.starts_with('.') {
            continue;
        }
        if line.ends_with(':') {
            continue; // label
        }
        let line = line.trim_end_matches(';').trim();
        // predicated branch: "@%p_0 bra skip0"
        if let Some(rest) = line.strip_prefix('@') {
            let mut it = rest.split_whitespace();
            let pred = it.next().ok_or_else(|| format!("line {ln}: bad @"))?;
            let op = it.next().ok_or_else(|| format!("line {ln}: bad @"))?;
            let target = it.next().ok_or_else(|| format!("line {ln}: bad @"))?;
            if op != "bra" {
                return Err(format!("line {ln}: unsupported predicated op {op}"));
            }
            out.push(Ins::BraIf(pred.to_string(), target.to_string()));
            continue;
        }
        let mut it = line.splitn(2, char::is_whitespace);
        let op = it.next().unwrap();
        let rest = it.next().unwrap_or("").trim();
        let operands: Vec<&str> = if rest.is_empty() {
            vec![]
        } else {
            rest.split(',').map(|s| s.trim()).collect()
        };
        let need = |n: usize| -> Result<(), String> {
            if operands.len() == n { Ok(()) } else {
                Err(format!("line {ln}: {op} wants {n} operands, got {}", operands.len()))
            }
        };
        let s = |i: usize| operands[i].to_string();
        let ins = match op {
            "mov.u32" => { need(2)?; Ins::MovU32(s(0), s(1)) }
            "cvt.u64.u32" => { need(2)?; Ins::CvtU64U32(s(0), s(1)) }
            "mad.wide.u32" => { need(4)?; Ins::MadWideU32(s(0), s(1), s(2), s(3)) }
            "ld.param.u64" => { need(2)?; Ins::LdParamU64(s(0), s(1)) }
            "ld.param.f32" => { need(2)?; Ins::LdParamF32(s(0), s(1)) }
            "shl.b64" => {
                need(3)?;
                let sh = s(2).parse::<u32>().map_err(|_| format!("line {ln}: bad shl"))?;
                Ins::ShlB64(s(0), s(1), sh)
            }
            "add.u64" => { need(3)?; Ins::AddU64(s(0), s(1), s(2)) }
            "setp.ge.u64" => { need(3)?; Ins::SetpGeU64(s(0), s(1), s(2)) }
            "ld.global.f32" => { need(2)?; Ins::LdGlobalF32(s(0), s(1)) }
            "fma.rn.f32" => { need(4)?; Ins::FmaF32(s(0), s(1), s(2), s(3)) }
            "st.global.f32" => { need(2)?; Ins::StGlobalF32(s(0), s(1)) }
            "ret" => { need(0)?; Ins::Ret }
            other => return Err(format!("line {ln}: unexpected opcode {other}")),
        };
        out.push(ins);
    }
    Ok(out)
}

fn main() {
    let negative = std::env::args().any(|a| a == "--negative");
    let ir = fma_kernel_ir();
    let ptx = match compile_ir(&ir) {
        Ok(p) => p,
        Err(e) => { eprintln!("emit error: {e}"); std::process::exit(2); }
    };
    let mut parsed = match parse_ptx(&ptx) {
        Ok(p) => p,
        Err(e) => { eprintln!("parse error: {e}"); std::process::exit(2); }
    };
    let exp = expected(&ir);

    if negative {
        // mutate: corrupt the store's source register, then require detection
        let mut mutated = false;
        for ins in parsed.iter_mut() {
            if let Ins::StGlobalF32(_, src) = ins {
                *src = "%f_999".to_string();
                mutated = true;
                break;
            }
        }
        if !mutated {
            eprintln!("negative test: no store found to mutate");
            std::process::exit(2);
        }
        if parsed == exp {
            eprintln!("NEGATIVE TEST FAILED: corrupted instruction was not detected");
            std::process::exit(1);
        }
        println!("negative test PASSED: corrupted `st.global` operand was caught");
        return;
    }

    if parsed == exp {
        println!("correspondence PASSED: {} instructions match compile-ir exactly", exp.len());
        return;
    }

    // report the first divergence
    let n = parsed.len().min(exp.len());
    for i in 0..n {
        if parsed[i] != exp[i] {
            println!("MISMATCH at instruction {i}:\n  emitted: {:?}\n  spec:    {:?}", parsed[i], exp[i]);
            std::process::exit(1);
        }
    }
    println!("MISMATCH in length: emitted {} vs spec {}", parsed.len(), exp.len());
    std::process::exit(1);
}
