# PersonaPlex - Arquitectura y Funcionamiento Completo

## 1. Que es PersonaPlex?

**PersonaPlex** es un modelo de IA conversacional de voz a voz en tiempo real y full-duplex, desarrollado por **NVIDIA**. Permite controlar la personalidad y la voz del asistente mediante:

- **Prompts de texto** para definir el rol y estilo conversacional
- **Condicionamiento de voz** mediante archivos de audio para mantener una voz consistente
- **Conversacion bidireccional simultanea** (full-duplex): el modelo puede hablar y escuchar al mismo tiempo

Esta basado en la arquitectura **Moshi** (de Kyutai) y el backbone **Helium LLM**, fine-tuneado por NVIDIA para control de voz y personalidad.

---

## 2. Arquitectura General

```
┌──────────────────────────────────────────────────┐
│            Servidor WebSocket (server.py)         │
│   - Puerto 8998, SSL, aiohttp                     │
│   - Maneja conexiones bidireccionales              │
│   - Codec Opus para audio comprimido               │
└──────────────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────┐
│          Moshi LM (Modelo de Lenguaje)            │
│   - 32 capas Transformer                           │
│   - Dimension: 4096                                │
│   - 32 cabezas de atencion                         │
│   - ~5.5 mil millones de parametros                │
│   - Procesa 17 streams en paralelo                 │
│     (1 texto + 16 codebooks de audio)              │
└──────────────────────────────────────────────────┘
                         │
            ┌────────────┼────────────┐
            ▼            ▼            ▼
     ┌───────────┐ ┌──────────┐ ┌───────────┐
     │   Mimi    │ │   Mimi   │ │   Mimi    │
     │  Encoder  │ │Quantizer │ │  Decoder  │
     │  (Audio   │ │(8 codes) │ │  (Audio   │
     │  -> Codes)│ │          │ │  <- Codes)│
     └───────────┘ └──────────┘ └───────────┘
```

### Componentes principales:

| Componente | Funcion | Parametros |
|------------|---------|------------|
| **Moshi LM** | Modelo de lenguaje principal (Transformer) | ~5.5B |
| **Mimi Encoder** | Codifica audio PCM a tokens discretos | ~3M |
| **Mimi Quantizer** | Cuantiza vectores latentes (VQ) | ~4.5M |
| **Mimi Decoder** | Decodifica tokens a audio PCM | ~3M |
| **Depformer** | Genera codebooks de audio dependientes | ~52M |

---

## 3. Capas del Transformer Principal

### 3.1 Configuracion del Modelo

```
Dimension del modelo:          4,096
Vocabulario de texto:          32,000 tokens (SentencePiece BPE)
Codebooks de audio (entrada):  16
Codebooks de audio (Depformer): 8
Cardinalidad de audio:         2,048 tokens por codebook
Cabezas de atencion:           32
Capas Transformer:             32
Dimension oculta FFN:          16,896 (4.125 x 4096)
Ventana de contexto:           3,000 frames = 240 segundos
Tipo de norma:                 RMS Norm (FP32)
Embedding posicional:          RoPE (Rotary Positional Embedding)
Activacion:                    SiLU (gating)
```

### 3.2 Flujo por Capa Transformer

Cada una de las 32 capas sigue esta estructura:

```
Entrada (B, T, 4096)
    │
    ▼
┌─────────────────────┐
│   RMS Norm (FP32)   │
└─────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│   Multi-Head Self-Attention (32 heads)  │
│   - Q, K, V proyecciones lineales       │
│   - RoPE en Q y K                        │
│   - Mascara causal (solo atiende pasado)│
│   - RingKVCache (buffer circular)        │
└─────────────────────────────────────────┘
    │
    ▼  (+ Residual)
    │
    ▼
┌─────────────────────┐
│   RMS Norm (FP32)   │
└─────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│   Feed-Forward Network (FFN)        │
│   Linear: 4096 -> 16,896            │
│   Split -> [gate, value]            │
│   Output = SiLU(gate) * value       │
│   Linear: 16,896 -> 4096            │
└─────────────────────────────────────┘
    │
    ▼  (+ Residual)
    │
Salida (B, T, 4096)
```

### 3.3 Mecanismo de Atencion

- **Tipo:** Scaled Dot-Product Attention con mascara causal
- **RoPE (Rotary Positional Embedding):** Rotacion basada en frecuencia aplicada a Q y K para codificar posiciones relativas
- **RingKVCache:** Cache circular pre-alocado para inferencia streaming eficiente
  - Capacidad fija = tamanio del contexto (3000 frames)
  - Indexacion modular para reusar memoria
  - Compatible con CUDA Graphs

### 3.4 Depformer (Dependency Former)

El Depformer genera los 8 codebooks de audio de salida de forma autoregresiva:

```
Configuracion Depformer:
- Dimension:           1,024
- Cabezas de atencion: 16
- Capas:               6
- Dimension oculta:    4,224 (4.125 x 1024)
- Contexto:            8 frames
- Proyeccion:          Multi-Linear (una por codebook)
```

Flujo:
```
Salida del Transformer Principal (4096)
    │
    ▼
Multi-Linear Projection (4096 -> 1024, una por codebook)
    │
    ▼
6 Capas Transformer (dim=1024, 16 heads)
    │
    ▼
Linear por codebook (1024 -> 2048)
    │
    ▼
8 tokens de audio generados secuencialmente
```

---

## 4. Mimi - Codec de Audio Neural

Mimi convierte audio crudo en tokens discretos y viceversa.

### 4.1 Encoder (SEANet)

```
Audio PCM (24kHz, mono)
    │
    ▼
Conv1d: 1 canal -> 64 filtros (kernel=7)
    │
    ▼
Bloque Residual + Downsampling x8
    ▼
Bloque Residual + Downsampling x6
    ▼
Bloque Residual + Downsampling x5
    ▼
Bloque Residual + Downsampling x4
    │
    Total downsampling: 8 x 6 x 5 x 4 = 960x
    │
    ▼
SEANet Transformer (8 capas, 8 heads, dim=2048)
    │
    ▼
Salida: Vectores latentes (dim=512, @ 12.5 Hz)
```

### 4.2 Quantizer (Split Residual VQ)

```
- 32 niveles de cuantizacion (n_q)
- 2,048 vectores por codebook (bins)
- Dimension: 256 entrada/salida
- Solo 8 codebooks usados para audio del agente
```

### 4.3 Decoder (SEANet inverso)

```
Tokens discretos
    │
    ▼
SEANet Transformer (8 capas, 8 heads)
    │
    ▼
Upsampling x4 + Bloque Residual
    ▼
Upsampling x5 + Bloque Residual
    ▼
Upsampling x6 + Bloque Residual
    ▼
Upsampling x8 + Bloque Residual
    │
    ▼
Conv1d final -> 1 canal audio
    │
    ▼
Audio PCM (24kHz, mono)
```

### Especificaciones de Audio

| Parametro | Valor |
|-----------|-------|
| Sample Rate | 24,000 Hz |
| Frame Rate | 12.5 Hz |
| Samples por frame | 1,920 |
| Duracion por frame | 80 ms |
| Canales | 1 (mono) |

---

## 5. Servidor WebSocket (server.py)

### 5.1 Inicializacion

```
main()
├── Carga modelo Mimi (encoder/decoder/quantizer)
├── Carga Tokenizer de texto (SentencePiece)
├── Carga modelo Moshi LM (32 capas Transformer)
├── Descarga voice prompts desde HuggingFace
├── Crea ServerState
├── Warmup (4 iteraciones de encode/step/decode)
└── Inicia servidor aiohttp en puerto 8998
```

### 5.2 Manejo de Conexiones (handle_chat)

Cada conexion WebSocket ejecuta 3 tareas concurrentes:

```
1. recv_loop()  - Recibe audio Opus del cliente
2. opus_loop()  - Procesa frames: Mimi encode -> LM step -> Mimi decode
3. send_loop()  - Envia audio Opus de respuesta al cliente
```

### 5.3 Procesamiento por Frame

```
Audio del usuario (Opus)
    │
    ▼ Decodificar Opus -> PCM
    │
    ▼ Buffer hasta 1920 samples (80ms)
    │
    ▼ Mimi Encode -> 16 codebooks
    │
    ▼ LM Step (x8 codebooks):
    │   ├── Texto forzado (tokens del prompt)
    │   ├── Audio muestreado (top-k sampling)
    │   └── Genera texto + 8 tokens audio
    │
    ▼ Mimi Decode -> PCM
    │
    ▼ Codificar PCM -> Opus
    │
    ▼ Enviar al cliente via WebSocket
```

---

## 6. Sistema de Delays

```
delays = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]
          T  A0 A1 A2 A3 A4 A5 A6 A7 A8 A9 ...

T = Texto (sin delay)
A0-A16 = Codebooks de audio (mezcla de 0 y 1 frame de delay)
```

Esto permite que algunos codebooks se predigan con informacion del futuro inmediato.

---

## 7. Voces Incluidas

PersonaPlex incluye 16 voces pre-empaquetadas:

| Categoria | Femeninas | Masculinas |
|-----------|-----------|------------|
| Natural | NATF0, NATF1, NATF2, NATF3 | NATM0, NATM1, NATM2, NATM3 |
| Variedad | VARF0-VARF4 | VARM0-VARM4 |

Formato: archivos `.pt` con embeddings pre-computados.

---

## 8. Dependencias

### Sistema
- Python >= 3.10
- CUDA Toolkit (GPU NVIDIA)
- libopus-dev (codec de audio)

### Python
```
torch          >= 2.2.0    # Framework de deep learning
numpy          >= 1.26     # Computacion numerica
safetensors    >= 0.4.0    # Carga segura de modelos
huggingface-hub >= 0.24    # Descarga de modelos
sentencepiece  == 0.2      # Tokenizacion de texto
sphn           >= 0.1.4    # Wrapper de Opus
aiohttp        >= 3.10.5   # Servidor HTTP asincrono
einops         == 0.7      # Manipulacion de tensores
```

### Frontend (Cliente Web)
- React 18 + TypeScript
- Vite (bundler)
- Tailwind CSS + DaisyUI
- WebSocket + Opus Recorder

---

## 9. Requisitos de Hardware

### Memoria GPU

| Componente | Tamanio (bfloat16) |
|------------|-------------------|
| LM (pesos) | ~11 GB |
| Mimi (pesos) | ~42 MB |
| KV-Cache | ~500 MB |
| Activaciones | ~2-3 GB |
| **Total (1 usuario)** | **~14-16 GB** |

### GPUs Recomendadas

| Escenario | GPU Minima | GPU Recomendada |
|-----------|-----------|-----------------|
| 1 usuario | RTX 3090 (24GB) + CPU offload | RTX 4090 (24GB) |
| 1 usuario (comodo) | A100 (40GB) | A100 (80GB) |
| Multi-usuario | 2x A100 | H100 |

### Rendimiento

| Metrica | Valor |
|---------|-------|
| Latencia por frame | ~70-80 ms |
| Latencia total (streaming) | ~200-300 ms |
| Contexto maximo | 240 segundos |

---

## 10. Licencia

- **Codigo:** MIT License
- **Pesos del modelo:** NVIDIA Open Model License
- **Repositorio HuggingFace:** `nvidia/personaplex-7b-v1`
