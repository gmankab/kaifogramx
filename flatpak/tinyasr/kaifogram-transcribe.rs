// SPDX-License-Identifier: GPL-3.0-or-later
//! Decode a single local Telegram voice or video note and write only its transcript.
//! Keeping inference in a child process bounds model lifetime and makes it cancellable.
use std::error::Error;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use tinyasr::{Models, Transcription, lid};

const RATE: usize = 16_000;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

// Model paths are resolved from the app's private index. No network or account
// access is needed here, even for automatic language detection.
struct Installed<'a> {
    vad: &'a str,
    lid: &'a str,
    paragraphs: &'a str,
    packs: &'a [String], // pairs of comma-separated language tags and file paths
}

impl Installed<'_> {
    fn detector(&self) -> Result<lid::Model> {
        let mut detector = lid::Model::from_file(self.lid)?;
        detector.set_threads(3);
        detector.set_vad(&std::fs::read(self.vad)?)?;
        Ok(detector)
    }

    fn load(&self, path: &str) -> Result<Models> {
        let mut model = Models::load_file(path, self.vad)?;
        if self.paragraphs != "-" {
            model.set_para_file(Some(Path::new(self.paragraphs)))?;
        }
        model.set_threads(4);
        Ok(model)
    }

    fn check(&self) -> Result<()> {
        self.detector()?;
        for pair in self.packs.chunks_exact(2) {
            let model = self.load(&pair[1])?;
            let languages = model.langs();
            if !pair[0].split(',').all(|tag| languages.contains(&tag)) {
                return Err("language pack does not match the catalog".into());
            }
        }
        Ok(())
    }
}

fn read_audio(input: &mut impl Read, seconds: usize) -> io::Result<Vec<f32>> {
    let mut bytes = Vec::with_capacity(seconds * RATE * 4);
    input.take(bytes.capacity() as u64).read_to_end(&mut bytes)?;
    if bytes.len() % 4 != 0 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn recognize(input: &mut impl Read, requested: &str, models: &Installed) -> Result<()> {
    let mut audio = read_audio(input, 30)?;
    let language = if requested == "auto" {
        let candidates: Vec<_> = models.packs.chunks_exact(2)
            .flat_map(|pair| pair[0].split(',')).collect();
        let detector = models.detector()?;
        loop {
            if audio.is_empty() {
                return Ok(());
            }
            if let Some((lang, _)) = detector.detect(&audio, &candidates) {
                break lang;
            }
            audio = read_audio(input, 30)?;
        }
    } else {
        requested.to_owned()
    };
    let pack = models.packs.chunks_exact(2)
        .find(|pair| pair[0].split(',').any(|tag| tag == language))
        .ok_or("unsupported language")?;
    let model = models.load(&pack[1])?;
    let mut transcript = Transcription::new(&model, &language, tinyasr::DEFAULT_BEAM)?;
    let mut out = io::stdout().lock();
    let mut first = true;
    loop {
        if audio.is_empty() {
            transcript.finish();
        } else {
            transcript.push(&audio);
        }
        for word in transcript.by_ref().flatten() {
            if !first && !word.join {
                out.write_all(b" ")?;
            }
            out.write_all(word.text.as_bytes())?;
            first = false;
        }
        if audio.is_empty() {
            return Ok(());
        }
        audio = read_audio(input, 5)?;
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--version"] {
        println!("{}", tinyasr::version());
        return Ok(());
    }
    let check = args.first().is_some_and(|s| s == "--check");
    let offset = if check { 1 } else { 2 };
    let [vad, lid, paragraphs, packs @ ..] = args.get(offset..).ok_or("missing arguments")? else {
        return Err("missing shared models".into());
    };
    if packs.is_empty() || packs.len() % 2 != 0 {
        return Err("missing language packs".into());
    }
    let models = Installed { vad, lid, paragraphs, packs };
    if check {
        return models.check();
    }
    let file = File::open(&args[0])?;
    if !file.metadata()?.is_file() {
        return Err("expected a regular file".into());
    }
    // Pass a seekable descriptor, never a media URL or a shell command. Disable
    // playlists and network protocols even if a file has a misleading extension.
    let mut decoder = Command::new("/usr/bin/ffmpeg")
        .args(["-nostdin", "-v", "quiet", "-xerror", "-protocol_whitelist", "fd",
               "-format_whitelist", "mov,ogg,mp3", "-threads", "1", "-i", "fd:",
               "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        .stdin(file)
        .stdout(Stdio::piped())
        .spawn()?;
    let result = recognize(&mut decoder.stdout.take().unwrap(), &args[1], &models);
    if result.is_err() {
        let _ = decoder.kill();
    }
    let status = decoder.wait()?;
    result?;
    if !status.success() {
        return Err("cannot decode audio".into());
    }
    Ok(())
}

fn main() -> ExitCode {
    if run().is_ok() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
