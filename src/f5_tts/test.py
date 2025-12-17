import os
import soundfile as sf
from f5_tts.api import F5TTS
from cached_path import cached_path
from f5_tts.infer.infer_gradio import generate_multistyle_speech

base_dir = os.path.dirname(__file__)

f5tts = F5TTS(
    ckpt_file=str(cached_path("hf://jpgallegoar/F5-Spanish/model_1200000.safetensors"))
)

# Prepare parameters
max_speech_types = 100
num_additional_speech_types = max_speech_types - 1

regular_audio = os.path.join(base_dir, "infer/examples/basic/basic_ref_en.wav")
regular_ref_text = "some call me nature, others call me mother nature."
gen_text = "{Regular} Hola, me gustaría pedir un sándwich, por favor. {Sorprendido} Me cago en todo lo cagable, es que de verdad, no entiendo cómo la gente puede ser tan estúpida. ¡Es que me hierve la sangre! JODER que esta pasando con la puta sociedad, me voy a volver loco macho. Todo por culpa del cerdo asqueroso Dario Poblete"

# Additional speech types
additional_speech_types = [
    {
        "name": "Sorprendido",
        "audio": os.path.join(base_dir, "infer/examples/basic/dalas.mp3"),
        "ref_text": "Tres mil laiks esta basura. Lo publicó el tres de junio y yo me di cuenta el uno de julio. Es de verdad, un completo y asqueroso asco. Pues bueno, que resulta, que mientras estaban falsificando laiks míos, usándome para llamar la atención, de paso acusandome de basura."
    },
]

speech_type_names = [st.get("name", "") for st in additional_speech_types] + [""] * (num_additional_speech_types - len(additional_speech_types))
speech_type_audios = [st.get("audio", "") for st in additional_speech_types] + [""] * (num_additional_speech_types - len(additional_speech_types))
speech_type_ref_texts = [st.get("ref_text", "") for st in additional_speech_types] + [""] * (num_additional_speech_types - len(additional_speech_types))

model_choice = "F5-TTS"
remove_silence = False

result = generate_multistyle_speech(
    regular_audio,
    regular_ref_text,
    gen_text,
    *speech_type_names,
    *speech_type_audios,
    *speech_type_ref_texts,
    model_choice,
    remove_silence,
)

if result:
    sr, audio_data = result
    sf.write(os.path.join(base_dir, "tests/multistyle_out.wav"), audio_data, sr)
