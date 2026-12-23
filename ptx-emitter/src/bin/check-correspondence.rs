// Strict correspondence checker.
//
// Parses the emitted PTX completely (directives, labels, predicated branch,
// prologue and body), fails on any unknown opcode / mismatched predicate /
// altered instruction, and compares the core against the AnTT-evaluated golden
// `ptx-model/golden/fma.ir.ptx`.
//
//   check-correspondence                  # positive
//   check-correspondence --negative-pred  # corrupt the @%p predicate
//   check-correspondence --negative-extra # inject an extra instruction

use ptx_emitter::{compile_ir, fma_kernel_ir, KernelIR};

const GOLDEN: &str = include_str!("../../../ptx-model/golden/fma.ir.ptx");

#[derive(Debug, Clone, PartialEq, Eq)]
enum FullIns {
    MovU32(String, String),
    CvtU64U32(String, String),
    MadWideU32(String, String, String, String),
    LdParamU64(String, String),
    LdParamF32(String, String),
    ShlB64(String, String, u32),
    AddU64(String, String, String),
    SetpGeU64(String, String, String),
    Bra(String, String),
    LdGlobalF32(String, String),
    FmaF32(String, String, String, String),
    StGlobalF32(String, String),
    Ret,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CoreIns {
    MadWide(i64, i64, i64, i64),
    Shl(i64, i64, i64),
    Add(i64, i64, i64),
    Setp(i64, i64, i64),
    LdG(i64, i64, i64),
    Fma(i64, i64, i64, i64),
    StG(i64, i64, i64),
    Ret,
}

struct Strict {
    directives: Vec<(String, String)>,
    labels: Vec<String>,
    ins: Vec<FullIns>,
}

fn operands(rest: &str) -> Vec<String> {
    if rest.trim().is_empty() {
        vec![]
    } else {
        rest.split(',').map(|s| s.trim().to_string()).collect()
    }
}

fn parse_strict(text: &str) -> Result<Strict, String> {
    let mut directives = Vec::new();
    let mut labels = Vec::new();
    let mut ins = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() || line == "{" || line == "}" || line == ")" || line == "(" {
            continue;
        }
        if line.starts_with('.') {
            // decls are skipped; the three architecture directives are checked
            let mut it = line.trim_end_matches(';').splitn(2, char::is_whitespace);
            let d = it.next().unwrap();
            let v = it.next().unwrap_or("").trim().to_string();
            if d == ".version" || d == ".target" || d == ".address_size" {
                directives.push((d.to_string(), v));
            }
            continue;
        }
        if line.ends_with(':') {
            labels.push(line.trim_end_matches(':').to_string());
            continue;
        }
        let line = line.trim_end_matches(';').trim();
        if let Some(rest) = line.strip_prefix('@') {
            let mut it = rest.split_whitespace();
            let pred = it.next().ok_or("bad @")?.to_string();
            let op = it.next().ok_or("bad @")?;
            let target = it.next().ok_or("bad @")?.to_string();
            if op != "bra" {
                return Err(format!("line {ln}: predicated op {op} not supported"));
            }
            ins.push(FullIns::Bra(pred, target));
            continue;
        }
        let mut it = line.splitn(2, char::is_whitespace);
        let op = it.next().unwrap();
        let ops = operands(it.next().unwrap_or(""));
        let need = |n: usize| -> Result<(), String> {
            if ops.len() == n { Ok(()) } else {
                Err(format!("line {ln}: {op} wants {n} operands, got {}", ops.len()))
            }
        };
        let ci = match op {
            "mov.u32" => { need(2)?; FullIns::MovU32(ops[0].clone(), ops[1].clone()) }
            "cvt.u64.u32" => { need(2)?; FullIns::CvtU64U32(ops[0].clone(), ops[1].clone()) }
            "mad.wide.u32" => { need(4)?; FullIns::MadWideU32(ops[0].clone(), ops[1].clone(), ops[2].clone(), ops[3].clone()) }
            "ld.param.u64" => { need(2)?; FullIns::LdParamU64(ops[0].clone(), ops[1].clone()) }
            "ld.param.f32" => { need(2)?; FullIns::LdParamF32(ops[0].clone(), ops[1].clone()) }
            "shl.b64" => {
                need(3)?;
                let sh = ops[2].parse::<u32>().map_err(|_| format!("line {ln}: bad shl"))?;
                FullIns::ShlB64(ops[0].clone(), ops[1].clone(), sh)
            }
            "add.u64" => { need(3)?; FullIns::AddU64(ops[0].clone(), ops[1].clone(), ops[2].clone()) }
            "setp.ge.u64" => { need(3)?; FullIns::SetpGeU64(ops[0].clone(), ops[1].clone(), ops[2].clone()) }
            "ld.global.f32" => { need(2)?; FullIns::LdGlobalF32(ops[0].clone(), ops[1].clone()) }
            "fma.rn.f32" => { need(4)?; FullIns::FmaF32(ops[0].clone(), ops[1].clone(), ops[2].clone(), ops[3].clone()) }
            "st.global.f32" => { need(2)?; FullIns::StGlobalF32(ops[0].clone(), ops[1].clone()) }
            "ret" => { need(0)?; FullIns::Ret }
            other => return Err(format!("line {ln}: unexpected opcode {other}")),
        };
        ins.push(ci);
    }
    Ok(Strict { directives, labels, ins })
}

fn expected_full(ir: &KernelIR) -> Vec<FullIns> {
    let r = &ir.regs;
    let r64 = |i: usize| format!("%r64_{i}");
    let f = |i: usize| format!("%f_{i}");
    let p = |i: usize| format!("%p_{i}");
    let prm = |i: usize| format!("[{}]", ir.params[i].name);
    vec![
        FullIns::MovU32("%r_tid".into(), "%tid.x".into()),
        FullIns::MovU32("%r_ctaid".into(), "%ctaid.x".into()),
        FullIns::MovU32("%r_ntid".into(), "%ntid.x".into()),
        FullIns::CvtU64U32(r64(r.tid), "%r_tid".into()),
        FullIns::MadWideU32(r64(r.gid), "%r_ctaid".into(), "%r_ntid".into(), r64(r.tid)),
        FullIns::LdParamU64(r64(r.base), prm(ir.base_param)),
        FullIns::LdParamU64(r64(r.len), prm(ir.len_param)),
        FullIns::LdParamF32(f(r.falpha), prm(ir.alpha_param)),
        FullIns::ShlB64(r64(r.off), r64(r.gid), 2),
        FullIns::AddU64(r64(r.addr), r64(r.base), r64(r.off)),
        FullIns::SetpGeU64(p(r.pguard), r64(r.gid), r64(r.len)),
        FullIns::Bra(p(r.pguard), "skip0".into()),
        FullIns::LdGlobalF32(f(r.fval), format!("[{}]", r64(r.addr))),
        FullIns::FmaF32(f(r.fres), f(r.fval), f(r.falpha), f(r.falpha)),
        FullIns::StGlobalF32(format!("[{}]", r64(r.addr)), f(r.fres)),
        FullIns::Ret,
    ]
}

fn num(s: &str) -> i64 {
    let t = s.trim().trim_matches(|c| c == '[' || c == ']');
    if t.contains("ctaid") { 100 }
    else if t.contains("ntid") { 101 }
    else { t.rsplit(|c: char| !c.is_ascii_digit()).next().unwrap_or("").parse().unwrap_or(-1) }
}

fn emitter_core(full: &[FullIns]) -> Vec<CoreIns> {
    let mut out = Vec::new();
    for i in full {
        match i {
            FullIns::MadWideU32(d, a, b, c) => out.push(CoreIns::MadWide(num(d), num(a), num(b), num(c))),
            FullIns::ShlB64(d, s, sh) => out.push(CoreIns::Shl(num(d), num(s), *sh as i64)),
            FullIns::AddU64(d, a, b) => out.push(CoreIns::Add(num(d), num(a), num(b))),
            FullIns::SetpGeU64(p, a, b) => out.push(CoreIns::Setp(num(p), num(a), num(b))),
            FullIns::LdGlobalF32(d, a) => out.push(CoreIns::LdG(num(d), num(a), 4)),
            FullIns::FmaF32(d, a, b, c) => out.push(CoreIns::Fma(num(d), num(a), num(b), num(c))),
            FullIns::StGlobalF32(a, s) => out.push(CoreIns::StG(num(a), num(s), 4)),
            FullIns::Ret => out.push(CoreIns::Ret),
            _ => {}
        }
    }
    out
}

fn parse_golden(text: &str) -> Vec<CoreIns> {
    let line = text.lines().find(|l| l.trim_start().starts_with("ldParam")).unwrap_or("");
    let mut out = Vec::new();
    for tok in line.split('∷') {
        let tok = tok.trim();
        if tok.is_empty() || tok == "[]" { continue; }
        let p: Vec<&str> = tok.split_whitespace().collect();
        let ci = match p[0] {
            "madWide" => {
                let d: i64 = p[1].parse().unwrap();
                let a: i64 = if p[2] == "0" { 100 } else { p[2].parse().unwrap() };
                let b: i64 = if p[3] == "1" { 101 } else { p[3].parse().unwrap() };
                CoreIns::MadWide(d, a, b, p[4].parse().unwrap())
            }
            "shlB64" => CoreIns::Shl(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "addU64" => CoreIns::Add(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "setpGe" => CoreIns::Setp(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "ldGlobal" => CoreIns::LdG(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "fmaRn" => CoreIns::Fma(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap()),
            "stGlobal" => CoreIns::StG(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "ret" => CoreIns::Ret,
            _ => continue,
        };
        out.push(ci);
    }
    out
}

fn check_directives(st: &Strict) -> Result<(), String> {
    let get = |name: &str| st.directives.iter().find(|(d, _)| d == name).map(|(_, v)| v.clone());
    if get(".version").as_deref() != Some("8.0") { return Err(format!(".version = {:?}", get(".version"))); }
    if get(".target").as_deref() != Some("sm_89") { return Err(format!(".target = {:?}", get(".target"))); }
    if get(".address_size").as_deref() != Some("64") { return Err(format!(".address_size = {:?}", get(".address_size"))); }
    Ok(())
}

fn main() {
    let neg_pred = std::env::args().any(|a| a == "--negative-pred");
    let neg_extra = std::env::args().any(|a| a == "--negative-extra");
    let ir = fma_kernel_ir();
    let ptx = compile_ir(&ir).expect("emit");
    let st = match parse_strict(&ptx) {
        Ok(s) => s,
        Err(e) => { eprintln!("strict parse error: {e}"); std::process::exit(2); }
    };
    let exp = expected_full(&ir);

    if neg_pred {
        let mut bad = st;
        let pguard = format!("%p_{}", ir.regs.pguard);
        for i in bad.ins.iter_mut() {
            if let FullIns::Bra(p, _) = i {
                *p = "%p_9".to_string();
            }
        }
        let caught = bad.ins != exp || !matches!(bad.ins.iter().find(|i| matches!(i, FullIns::Bra(..))), Some(FullIns::Bra(p, _)) if *p == pguard);
        if caught { println!("negative test PASSED: corrupted @%p predicate caught"); }
        else { eprintln!("NEGATIVE TEST FAILED: corrupted predicate not detected"); std::process::exit(1); }
        return;
    }
    if neg_extra {
        let mut bad = st;
        bad.ins.insert(3, FullIns::Ret); // inject an extra instruction
        if bad.ins != exp { println!("negative test PASSED: injected extra instruction caught"); }
        else { eprintln!("NEGATIVE TEST FAILED: extra instruction not detected"); std::process::exit(1); }
        return;
    }

    if let Err(e) = check_directives(&st) { eprintln!("directive mismatch: {e}"); std::process::exit(1); }
    if !st.labels.iter().any(|l| l == "skip0") { eprintln!("missing skip0 label"); std::process::exit(1); }
    if st.ins != exp {
        let n = st.ins.len().min(exp.len());
        for i in 0..n {
            if st.ins[i] != exp[i] {
                println!("MISMATCH at {i}:\n  emitted: {:?}\n  expected: {:?}", st.ins[i], exp[i]);
                std::process::exit(1);
            }
        }
        println!("MISMATCH length: {} vs {}", st.ins.len(), exp.len());
        std::process::exit(1);
    }
    let core = emitter_core(&st.ins);
    let golden = parse_golden(GOLDEN);
    if core != golden {
        println!("GOLDEN MISMATCH: emitter core {core:?} vs golden {golden:?}");
        std::process::exit(1);
    }
    println!(
        "strict correspondence PASSED: {} instructions (incl. @p bra/labels/directives) + {} golden core match AnTT",
        st.ins.len(), golden.len()
    );
}
