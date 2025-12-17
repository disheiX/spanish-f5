import os
import asyncio
import websockets
import struct
import torch
import torchaudio
from threading import Thread
from cached_path import cached_path


base_dir = os.path.dirname(__file__)

import gc
import traceback


from f5_tts.infer.utils_infer import infer_batch_process, preprocess_ref_audio_text, load_vocoder, load_model
from f5_tts.model.backbones.dit import DiT


class TTSStreamingProcessor:
    def __init__(self, ckpt_file, vocab_file, ref_audio, ref_text, device=None, dtype=torch.float32):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load the model using the provided checkpoint and vocab files
        self.model = load_model(
            model_cls=DiT,
            model_cfg=dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
            ckpt_path=ckpt_file,
            mel_spec_type="vocos",  # or "bigvgan" depending on vocoder
            vocab_file=vocab_file,
            ode_method="euler",
            use_ema=True,
            device=self.device,
        ).to(self.device, dtype=dtype)

        # Load the vocoder
        self.vocoder = load_vocoder(is_local=False)

        # Set sampling rate for streaming
        self.sampling_rate = 24000  # Consistency with client

        # Set reference audio and text
        self.ref_audio = ref_audio
        self.ref_text = ref_text

        # Warm up the model
        self._warm_up()

    def _warm_up(self):
        """Warm up the model with a dummy input to ensure it's ready for real-time processing."""
        print("Warming up the model...")
        ref_audio, ref_text = preprocess_ref_audio_text(self.ref_audio, self.ref_text)
        audio, sr = torchaudio.load(ref_audio)
        gen_text = "Warm-up text for the model."

        # Pass the vocoder as an argument here
        infer_batch_process((audio, sr), ref_text, [gen_text], self.model, self.vocoder, device=self.device)
        print("Warm-up completed.")

    def generate_stream(self, text, play_steps_in_s=0.5):
        """Generate audio in chunks and yield them in real-time."""
        # Preprocess the reference audio and text
        ref_audio, ref_text = preprocess_ref_audio_text(self.ref_audio, self.ref_text)

        # Load reference audio
        audio, sr = torchaudio.load(ref_audio)

        # Run inference for the input text
        audio_chunk, final_sample_rate, _ = infer_batch_process(
            (audio, sr),
            ref_text,
            [text],
            self.model,
            self.vocoder,
            device=self.device,  # Pass vocoder here
        )

        # Break the generated audio into chunks and send them
        chunk_size = int(final_sample_rate * play_steps_in_s)

        for i in range(0, len(audio_chunk), chunk_size):
            chunk = audio_chunk[i : i + chunk_size]

            # Check if it's the final chunk
            if i + chunk_size >= len(audio_chunk):
                chunk = audio_chunk[i:]

            # Avoid sending empty or repeated chunks
            if len(chunk) == 0:
                break

            # Pack and send the audio chunk
            packed_audio = struct.pack(f"{len(chunk)}f", *chunk)
            yield packed_audio

        # Ensure that no final word is repeated by not resending partial chunks
        if len(audio_chunk) % chunk_size != 0:
            remaining_chunk = audio_chunk[-(len(audio_chunk) % chunk_size) :]
            packed_audio = struct.pack(f"{len(remaining_chunk)}f", *remaining_chunk)
            yield packed_audio


async def handle_websocket(websocket, path, processor):
    try:
        async for message in websocket:
            try:
                text = message.strip()

                # Stream audio chunks to the client
                async for audio_chunk in async_generate_stream(processor, text):
                    await websocket.send(audio_chunk)

                await websocket.send("END_OF_AUDIO")

            except Exception as inner_e:
                print(f"Error during processing: {inner_e}")
                traceback.print_exc()
                break
    except Exception as e:
        print(f"WebSocket error: {e}")
        traceback.print_exc()

# Wrap generator into an async-compatible generator
async def async_generate_stream(processor, text):
    loop = asyncio.get_event_loop()

    for audio_chunk in processor.generate_stream(text):
        # Yield control to the event loop (simulate async)
        await asyncio.sleep(0)
        yield audio_chunk

def start_websocket_server(processor, host="0.0.0.0", port=9998):
    print(f"WebSocket server listening on ws://{host}:{port}")
    return websockets.serve(lambda ws, path: handle_websocket(ws, path, processor), host, port)


if __name__ == "__main__":
    try:
        ckpt_file = str(cached_path("hf://jpgallegoar/F5-Spanish/model_1200000.safetensors"))
        vocab_file = ""  # Add vocab file path if needed
        ref_audio = os.path.join(base_dir, "infer/examples/basic/dalas.mp3")
        ref_text = "Tres mil laiks esta basura..."

        processor = TTSStreamingProcessor(
            ckpt_file=ckpt_file,
            vocab_file=vocab_file,
            ref_audio=ref_audio,
            ref_text=ref_text,
            dtype=torch.float32,
        )

        asyncio.run(start_websocket_server(processor))
        asyncio.get_event_loop().run_forever()

    except KeyboardInterrupt:
        gc.collect()
