use ptx_emitter::{compile_ir, fma_kernel_ir};

fn main() {
    match compile_ir(&fma_kernel_ir()) {
        Ok(ptx) => {
            eprintln!(
                "emit-ptx: fnv1a64={:#018x}",
                ptx_emitter::fnv1a64(ptx.as_bytes())
            );
            print!("{ptx}")
        }
        Err(e) => {
            eprintln!("emit error: {e}");
            std::process::exit(1);
        }
    }
}
