# Micrófono Local con Wake-Word ("Hey Jarvis") para Puente TCP en Nobara Linux

Este proyecto implementa un asistente de voz **100 % local** (sin enviar audio a la nube) en dos etapas:
1. **openWakeWord**: escucha continuamente con bajo consumo de recursos hasta detectar la palabra clave `hey_jarvis`.
2. **faster-whisper**: transcribe en español únicamente el comando pronunciado después de la activación y lo envía vía TCP (`:8766`) al puente de Nobara Linux.

---

## Requisitos previos

* Sistema operativo: **Nobara Linux** (o distribuciones Linux compatibles con `sounddevice` / `portaudio`).
* Python 3.10+ y espacio libre suficiente en disco (al menos **3 GB** recomendados para dependencias y modelos).
* El servidor puente TCP corriendo en la máquina de Nobara (puerto `8766/tcp` habilitado en el firewall si se conecta desde otro equipo de la red).

---

## Instalación

### 1. Instalar dependencias del sistema y crear el entorno virtual

```bash
sudo dnf install -y portaudio
mkdir -p ~/jarvis_mic && cd ~/jarvis_mic
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar librerías de Python y descargar el modelo `hey_jarvis`

Se utiliza `--no-cache-dir` para evitar acumular archivos temporales innecesarios durante la instalación:

```bash
pip install --upgrade pip
pip install --no-cache-dir openwakeword onnxruntime faster-whisper sounddevice numpy
python3 -c "import openwakeword; openwakeword.utils.download_models(['hey_jarvis'])"
```

### 3. Crear el script `microfono_jarvis.py`

```bash
cat << 'EOF' > ~/jarvis_mic/microfono_jarvis.py
import json
import socket
import numpy as np
import sounddevice as sd
from openwakeword.model import Model
from faster_whisper import WhisperModel

# --- Configuración de red (Puente TCP de Nobara) ---
NOBARA_IP = "127.0.0.1"  # Reemplazar por la IP de Nobara (ver con `hostname -I`) si corre en otra PC
NOBARA_PORT = 8766

# --- Configuración de audio y modelos ---
SAMPLE_RATE = 16000
CHUNK_SIZE = 1280
UMBRAL_ACTIVACION = 0.5
SEGUNDOS_COMANDO = 4

print("Cargando modelos locales...")
oww = Model(
    wakeword_models=["hey_jarvis"],
    inference_framework="onnx",
    vad_threshold=0.5,
)
# Puedes usar "base" (~150 MB) para menor consumo o "small" para mayor precisión en español
whisper = WhisperModel("base", device="cpu", compute_type="int8")


def enviar_a_nobara(frase: str, timeout: float = 10.0) -> dict:
    """Envía la frase transcrita al puente TCP y devuelve la respuesta JSON."""
    payload = json.dumps({"text": frase}, ensure_ascii=False) + "\n"
    try:
        with socket.create_connection((NOBARA_IP, NOBARA_PORT), timeout=timeout) as sock:
            sock.sendall(payload.encode("utf-8"))
            data = b""
            while not data.endswith(b"\n"):
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        if not data:
            return {"status": "error", "reason": "empty_response"}
        return json.loads(data.decode("utf-8"))
    except (socket.timeout, ConnectionRefusedError, OSError) as e:
        return {"status": "connection_error", "reason": str(e)}


def main():
    print("Escuchando en espera de 'Hey Jarvis'... (Ctrl+C para salir)")
    chunks_por_comando = int(SAMPLE_RATE * SEGUNDOS_COMANDO / CHUNK_SIZE)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE,
    ) as stream:
        while True:
            audio_chunk, _ = stream.read(CHUNK_SIZE)
            frame = audio_chunk.flatten()
            prediccion = oww.predict(frame)

            if prediccion.get("hey_jarvis", 0.0) >= UMBRAL_ACTIVACION:
                print(f"\n[Activado] Escuchando orden ({SEGUNDOS_COMANDO}s)...")

                bloques = []
                for _ in range(chunks_por_comando):
                    bloque, _ = stream.read(CHUNK_SIZE)
                    bloques.append(bloque.flatten())

                oww.reset()

                audio_int16 = np.concatenate(bloques)
                audio_f32 = audio_int16.astype(np.float32) / 32768.0

                segmentos, _ = whisper.transcribe(
                    audio_f32,
                    language="es",
                    beam_size=5,
                    vad_filter=True,
                )
                comando = " ".join(seg.text.strip() for seg in segmentos).strip()

                if not comando:
                    print("[STT] No se detectó ninguna orden.")
                    continue

                frase_final = (
                    comando if "jarvis" in comando.lower() else f"hey jarvis {comando}"
                )
                print(f"[STT] Enviando: {frase_final}")
                respuesta = enviar_a_nobara(frase_final)
                print(f"[Robot] Respuesta: {respuesta}")
                print("\nEsperando 'Hey Jarvis'...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDetenido por el usuario.")
EOF
```

---

## Uso

1. Asegúrate de que el puente TCP esté activo en Nobara (`puerto 8766`).
2. Ejecuta el script desde el entorno virtual:

```bash
~/jarvis_mic/.venv/bin/python3 ~/jarvis_mic/microfono_jarvis.py
```

3. Di **"Hey Jarvis"**, espera el aviso `[Activado]` y pronuncia tu comando (por ejemplo, *"ve a la cocina"*).

---

## Solución de problemas comunes

* **`OSError: [Errno 28] No queda espacio en el dispositivo`**: Libera espacio en el disco (`df -h`), limpia cachés (`pip cache purge`, `sudo dnf clean all`) y usa `--no-cache-dir` al instalar paquetes.
* **`SyntaxError` al ejecutar el script**: Verifica que la primera línea de `microfono_jarvis.py` sea `import json` y no un comando de shell pegado por error.
* **`connection_error` al enviar al puente**: Confirma que el servidor puente esté corriendo, que `NOBARA_IP` sea correcta y que el puerto `8766/tcp` esté abierto en el firewall (`sudo firewall-cmd --add-port=8766/tcp`).
