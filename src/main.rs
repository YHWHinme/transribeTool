use rig::{
    AgentBuilder,
    providers::openai::{OpenAIConfig, wire::Dialect},
};
use std::{
    env,
    fs::File,
    io::{Read, Write},
};
use std::{fmt::Error, path::PathBuf};
use transcribe_rs::{
    WhisperAccelerator, set_whisper_accelerator,
    whisper_cpp::{WhisperEngine, WhisperInferenceParams},
};

// Var initialization
const SYSTEM_PROMPT: &str = "You are a helpful assistant that gives summaries about youtube videos focusing on the concepts the presenter is trying to convey. Make sure to write in markdown in a way the reader can see understand easily";

// NOTE: Functions
fn persist_file(file_name: &str, input_contents: &str) -> std::io::Result<()> {
    let mut file = File::create(file_name)?;
    file.write_all(input_contents.as_bytes())?;
    Ok(())
}

async fn brain(input_prompt: &str, system_prompt: &str) -> Result<String, Error> {
    let model: &str = &env::var("MODEL").unwrap();
    // --- OpenAI / rig setup ---
    let acme: Dialect = Dialect::gateway("acme", "http://localhost:20128/v1", "OMNIROUTE_API_KEY");
    let client = OpenAIConfig::from_env_with(&acme).unwrap().client();
    let model = client.completion(model);

    let agent = AgentBuilder::new(model).preamble(system_prompt).build();

    let response = agent.prompt(input_prompt).await.unwrap().output();
    Ok(response.to_string())
}


#[tokio::main()]
async fn main() {
    // Get URL argument
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <youtube_url>", std::env::args().next().unwrap());
        std::process::exit(1);
    }

    let youtube_url = &args[1];

    // Extract video title
    let title = get_youtube_title()?;

    println!("Video title: {}", title);

    // Var setup
    let whisper_env = &env::var("WHISPER_PATH").unwrap();
    let soundfile_env = &env::var("SOUNDFILE_PATH").unwrap();

    // Options
    set_whisper_accelerator(WhisperAccelerator::Gpu);
    // Loading data
    let mut engine = WhisperEngine::load(&PathBuf::from(whisper_env)).unwrap();
    let samples = transcribe_rs::audio::read_wav_samples(&PathBuf::from(soundfile_env)).unwrap();

    let transcript = engine // Don't really understand the makeup of this variable
        .transcribe_with(
            &samples,
            &WhisperInferenceParams {
                initial_prompt: Some(title.to_string()), // Use the video title as initial prompt
                ..Default::default()
            },
        )
        .unwrap()
        .text;

    // Generation
    let ai_resp = brain(&transcript, SYSTEM_PROMPT).await.unwrap();

    // Persistance
    persist_file("/Output/Summary.txt", &ai_resp);

    // Finishing
    println!("{}", ai_resp);
}
