// Independent correspondence checker driven by the AnTT-evaluated golden.
//
// It parses the emitted PTX core back into a canonical numeric instruction
// list and compares it 1-to-1 with `ptx-model/golden/fma.ir.ptx` — the output
// of `antt nf ptx-model/compiler.antt golden-fma` — rather than a hand-written
// Rust table. Registers 0/1 in the golden's `madWide` are bound to the special
// ctaid/ntid registers by the prologue convention.
//
//   check-correspondence            # positive
//   check-correspondence --negative # mutate the emitter core; must be caught

use ptx_emitter::{compile_ir, fma_kernel_ir};

const GOLDEN: &str = include_str!("../../../ptx-model/golden/fma.ir.ptx");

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

fn num(s: &str) -> i64 {
    let t = s.trim().trim_matches(|c| c == '[' || c == ']');
    if t.contains("ctaid") {
        100
    } else if t.contains("ntid") {
        101
    } else {
        t.rsplit(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or("")
            .parse()
            .unwrap_or(-1)
    }
}

fn parse_emitter_core(text: &str) -> Vec<CoreIns> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.split("//").next().unwrap_or("").trim().trim_end_matches(';').trim();
        if line.is_empty() || line.starts_with('.') || line.starts_with('@') || line.ends_with(':') {
            continue;
        }
        let mut it = line.splitn(2, char::is_whitespace);
        let op = it.next().unwrap();
        let rest = it.next().unwrap_or("").trim();
        let ops: Vec<&str> = if rest.is_empty() {
            vec![]
        } else {
            rest.split(',').map(|s| s.trim()).collect()
        };
        let ci = match op {
            "mad.wide.u32" => CoreIns::MadWide(num(ops[0]), num(ops[1]), num(ops[2]), num(ops[3])),
            "shl.b64" => CoreIns::Shl(num(ops[0]), num(ops[1]), ops[2].parse().unwrap()),
            "add.u64" => CoreIns::Add(num(ops[0]), num(ops[1]), num(ops[2])),
            "setp.ge.u64" => CoreIns::Setp(num(ops[0]), num(ops[1]), num(ops[2])),
            "ld.global.f32" => CoreIns::LdG(num(ops[0]), num(ops[1]), 4),
            "fma.rn.f32" => CoreIns::Fma(num(ops[0]), num(ops[1]), num(ops[2]), num(ops[3])),
            "st.global.f32" => CoreIns::StG(num(ops[0]), num(ops[1]), 4),
            "ret" => CoreIns::Ret,
            _ => continue,
        };
        out.push(ci);
    }
    out
}

fn parse_golden(text: &str) -> Vec<CoreIns> {
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("ldParam"))
        .unwrap_or("");
    let mut out = Vec::new();
    for tok in line.split('∷') {
        let tok = tok.trim();
        if tok.is_empty() || tok == "[]" {
            continue;
        }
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
            _ => continue, // ldParam, ldParamF: prologue bindings
        };
        out.push(ci);
    }
    out
}

fn main() {
    let negative = std::env::args().any(|a| a == "--negative");
    let ir = fma_kernel_ir();
    let ptx = compile_ir(&ir).expect("emit");
    let mut emitted = parse_emitter_core(&ptx);
    let golden = parse_golden(GOLDEN);

    if negative {
        let mut mutated = false;
        for ins in emitted.iter_mut() {
            if let CoreIns::StG(_, src, _) = ins {
                *src = 999;
                mutated = true;
                break;
            }
        }
        if !mutated {
            eprintln!("negative test: no store found");
            std::process::exit(2);
        }
        if emitted == golden {
            eprintln!("NEGATIVE TEST FAILED: corrupt store not detected");
            std::process::exit(1);
        }
        println!("negative test PASSED: corrupt `st.global` operand caught vs AnTT golden");
        return;
    }

    if emitted == golden {
        println!(
            "golden correspondence PASSED: {} core instructions match the AnTT-evaluated compile-ir",
            golden.len()
        );
        return;
    }
    let n = emitted.len().min(golden.len());
    for i in 0..n {
        if emitted[i] != golden[i] {
            println!("MISMATCH at {i}:\n  emitted: {:?}\n  golden:  {:?}", emitted[i], golden[i]);
            std::process::exit(1);
        }
    }
    println!("MISMATCH length: emitted {} vs golden {}", emitted.len(), golden.len());
    std::process::exit(1);
}
