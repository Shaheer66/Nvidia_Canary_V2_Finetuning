# System dependencies: sudo apt update && sudo apt install ffmpeg -y
# Python dependencies: pip install pydub num2words pandas tqdm

import os
import json
import glob
import subprocess
import pandas as pd
from pydub import AudioSegment
from pydub.silence import split_on_silence
from num2words import num2words
import re
import gc
from tqdm import tqdm
import multiprocessing

# ================= CONFIGURATION =================
BASE_DATA_DIR ="/home/sa-admin/nemo_code/large_data"
FOLDERS_TO_PROCESS = ["yt_processed_data"]
OUTPUT_DIR = "/home/sa-admin/nemo_code/large_data/preprocessed_data"

SAMPLE_RATE = 16000
CHANNELS = 1

# Safely allocate CPU threads for FFmpeg to prevent system lockups
SYSTEM_CORES = multiprocessing.cpu_count()
FFMPEG_THREADS = str(max(1, SYSTEM_CORES // 2)) 
# =================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
WAV_OUT = os.path.join(OUTPUT_DIR, "wavs")
os.makedirs(WAV_OUT, exist_ok=True)

def normalize_text_pt_br(text):
    """Robust text normalization preserving Brazilian Portuguese accents."""
    text = text.lower()
    
    def replace_num(match):
        try:
            return num2words(int(match.group()), lang='pt_BR')
        except:
            return match.group()
            
    text = re.sub(r'\d+', replace_num, text)
    # Preserve specific PT-BR accents
    text = re.sub(r'[^a-záéíóúâêîôûãõç\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_audio(input_path, output_path):
    """Production-safe ffmpeg execution with thread limiting and buffer suppression."""
    cmd = [
        'ffmpeg', '-y', '-i', input_path,
        '-ar', str(SAMPLE_RATE),
        '-ac', str(CHANNELS),
        '-threads', FFMPEG_THREADS,
        output_path
    ]
    # DEVNULL prevents the OS from hanging due to unread standard error/output buffers
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

def get_duration(path):
    """Zero-memory footprint duration extraction using ffprobe."""
    cmd = [
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration', 
        '-of', 'default=noprint_wrappers=1:nokey=1', path
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return float(result.stdout.strip())
    except Exception:
        return 0.0

manifest_entries = []

for folder_name in FOLDERS_TO_PROCESS:
    print(f"\n>>> Processing Folder: {folder_name}")
    folder_path = os.path.join(BASE_DATA_DIR, folder_name)
    
    audio_dir = os.path.join(folder_path, "audios") # Note: adjust to "audios" if your folder is named that
    label_dir = os.path.join(folder_path, "labels")
    
    if not os.path.exists(audio_dir):
        # Fallback check just in case folder is named "audios" instead of "audio"
        audio_dir = os.path.join(folder_path, "audios")
        if not os.path.exists(audio_dir):
            print(f"Skipping {folder_name}: Audio directory not found.")
            continue

    audio_files = glob.glob(os.path.join(audio_dir, "*.wav"))
    
    for audio_path in tqdm(audio_files, desc=f"Files in {folder_name}"):
        base_name = os.path.basename(audio_path).replace(".wav", "")
        txt_path = os.path.join(label_dir, f"{base_name}.txt")
        
        if not os.path.exists(txt_path):
            continue

        # --- SAFE FILE READING (UTF-8 -> ISO-8859-1 Fallback) ---
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                raw_text = f.read()
        except UnicodeDecodeError:
            with open(txt_path, 'r', encoding='iso-8859-1') as f:
                raw_text = f.read()
        
        clean_text = normalize_text_pt_br(raw_text)
        if not clean_text:
            continue
            
        # --- PATH 1: ALREADY CHUNKED (yt_processed_data) ---
        if folder_name == "yt_processed_data":
            out_file = os.path.join(WAV_OUT, f"yt_{base_name}.wav")
            process_audio(audio_path, out_file)
            duration = get_duration(out_file)
            
            if duration > 0.1:
                manifest_entries.append({
                    "audio_filepath": os.path.abspath(out_file),
                    "duration": duration,
                    "text": clean_text
                })
        
        # --- PATH 2: REQUIRES CHUNK SPLITTING (Gold Standard Datasets) ---
        else:
            try:
                audio = AudioSegment.from_file(audio_path)
                chunks = split_on_silence(audio, min_silence_len=500, silence_thresh=-40, keep_silence=200)
                
                words = clean_text.split()
                if len(chunks) > 0 and len(words) > 0:
                    words_per_chunk = max(1, len(words) // len(chunks))
                    
                    for i, chunk in enumerate(chunks):
                        chunk_name = f"{folder_name.replace(' ', '_')}_{base_name}_chunk{i}.wav"
                        chunk_path = os.path.join(WAV_OUT, chunk_name)
                        
                        # Direct export
                        chunk.export(chunk_path, format="wav", parameters=["-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS)])
                        
                        # Estimate text alignment
                        start_idx = i * words_per_chunk
                        end_idx = (i + 1) * words_per_chunk if i < len(chunks) - 1 else len(words)
                        chunk_text = " ".join(words[start_idx:end_idx])
                        
                        duration = len(chunk) / 1000.0
                        if 0.5 < duration < 20.0 and len(chunk_text.strip()) > 0:
                            manifest_entries.append({
                                "audio_filepath": os.path.abspath(chunk_path),
                                "duration": duration,
                                "text": chunk_text.strip()
                            })
                            
            except Exception as e:
                print(f"\nError processing {base_name}: {e}")
            
            finally:
                # --- EXPLICIT MEMORY CLEANUP ---
                # This guarantees that large RAM blocks are freed immediately, preventing OOM crashes.
                if 'audio' in locals(): del audio
                if 'chunks' in locals(): del chunks
                gc.collect()

# --- MANIFEST GENERATION ---
if manifest_entries:
    print("\n>>> Generating train/val manifests...")
    df = pd.DataFrame(manifest_entries)
    
    # Shuffle dataset safely
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_idx = int(len(df) * 0.9)

    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]

    def save_manifest(dataframe, filename):
        path = os.path.join(OUTPUT_DIR, filename)
        with open(path, 'w', encoding='utf-8') as f:
            for _, row in dataframe.iterrows():
                f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")

    save_manifest(train_df, "train_manifest.json")
    save_manifest(val_df, "val_manifest.json")

    print(f"\n>>> PREPROCESSING COMPLETE!")
    print(f"Total Entries: {len(df)} (Train: {len(train_df)}, Val: {len(val_df)})")
    print(f"Manifests saved in: {OUTPUT_DIR}")
else:
    print("\n>>> ERROR: No manifest entries created. Check your folder paths.")
