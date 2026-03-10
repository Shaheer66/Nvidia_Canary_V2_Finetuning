import os
import warnings
from pathlib import Path
import librosa
import soundfile as sf
from tqdm import tqdm
from nemo.collections.asr.models import ASRModel

# Suppress warnings for cleaner CMD
warnings.filterwarnings("ignore")

def process_canary_batch(parent_dirs):
    print("\n[1/2] Initializing NVIDIA Canary-1b-v2...")
    model = ASRModel.from_pretrained(model_name="nvidia/canary-1b-v2")

    # 1. Map out the specific Audio -> Label paths
    tasks = []
    for root in parent_dirs:
        root_path = Path(root).expanduser()
        audio_dir = root_path / "audios"
        label_dir = root_path / "labels"

        if audio_dir.exists() and label_dir.exists():
            # Find all wav files in the 'audios' folder
            for wav_file in audio_dir.glob("*.wav"):
                tasks.append({
                    'input': wav_file,
                    'output_folder': label_dir
                })
        else:
            print(f"Warning: Missing 'audios' or 'labels' folder in {root}")

    if not tasks:
        print("Error: No .wav files found in the specified 'audios' folders.")
        return

    print(f"[2/2] Found {len(tasks)} files. Starting transcription...\n")

    # 2. Process with CMD Progress Bar
    with tqdm(total=len(tasks), desc="Processing", unit="file", colour='cyan') as pbar:
        for task in tasks:
            audio_path = task['input']
            label_folder = task['output_folder']
            
            try:
                pbar.set_postfix_str(f"File: {audio_path.name[:15]}")

                # Pre-processing (16kHz, Mono)
                signal, _ = librosa.load(audio_path, sr=16000, mono=True)
                temp_wav = audio_path.with_suffix('.temp.wav')
                sf.write(temp_wav, signal, 16000)

                # Inference
                output = model.transcribe(
                    [str(temp_wav)], 
                    source_lang='pt', 
                    target_lang='pt'
                )

                # Define output path: labels/filename_nemo_can.txt
                output_filename = f"{audio_path.stem}_nemo_can.txt"
                final_output_path = label_folder / output_filename
                
                # Save transcription
                with open(final_output_path, 'w', encoding='utf-8') as f:
                    text = output[0].text if hasattr(output[0], 'text') else output[0]
                    f.write(text)

                # Cleanup temp file
                if temp_wav.exists():
                    os.remove(temp_wav)
                
                pbar.update(1)

            except Exception as e:
                tqdm.write(f"FAILED {audio_path.name}: {e}")
                pbar.update(1)

    print("\nDone! All transcriptions saved to 'labels' folders.")

if __name__ == "__main__":
    # Your specific dataset roots
    target_roots = [
        "~/nemo_canary/Gold Standard Dataset",
        "~/nemo_canary/Gold Standard RT"
    ]
    
    process_canary_batch(target_roots)
