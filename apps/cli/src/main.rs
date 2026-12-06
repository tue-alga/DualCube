use std::env;

// Faster than the system allocator, especially with many threads.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    // INFO and above from all crates, to stderr.
    tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).with_writer(std::io::stderr).without_time().init();

    if let Err(err) = cli::cli_main(env::args().collect()) {
        // (Usage errors print as clap formats them.)
        if let Some(usage) = err.downcast_ref::<clap::Error>() {
            usage.exit();
        }
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
