# comfybench

Ett litet benchmark-labb för ComfyUI-arbetsflöden. Det kör en matris av produktprompter × seeds ×
antal steg genom ComfyUI:s HTTP-API och mäter varje bild, så att det går att jämföra modeller,
samplers och inställningar med siffror i stället för magkänsla.

## Vad som mäts

| Mått | Hur | Varför |
|---|---|---|
| **Färgtrohet** | Dominerande färg via k-means över pixlar med mättnad ≥ 0,25 (bakgrund bortfiltrerad), ΔE (CIE76) mot produktens målfärg i Lab | En röd sko som blir vinröd är fel produkt. Under ~2 syns ingen skillnad, över ~10 är det en annan färg. |
| **Skärpa** | Varians av Laplace-filtrerad gråskala | Fångar suddiga resultat vid för få steg. |
| **Determinism** | SSIM mellan två körningar med samma seed | Ett produktionsflöde måste gå att återskapa. |
| **Spridning mellan seeds** | Maximalt Hamming-avstånd mellan perceptuella hashar | Hur mycket kompositionen varierar. |
| **Produkttrohet i img2img** | SSIM mellan original och variant vid låg denoise | Hur mycket av produkten som överlever en variant. |
| **Tid** | Väggtid per bild från `/prompt` till färdig bild | Kostnad per bild. |

## Arbetsflöden

`workflows/` innehåller två grafer i ComfyUI:s API-format: `txt2img_turbo` och `img2img_turbo`
(CheckpointLoader → CLIPTextEncode → KSampler → VAEDecode → SaveImage, img2img via LoadImage →
VAEEncode). `comfybench/workflow.py` sätter prompt, seed, steg och storlek i kod och validerar att
varje länk pekar på en nod som finns innan grafen skickas.

## Köra

```bash
# ComfyUI igång på 127.0.0.1:8188 med sd_turbo.safetensors i models/checkpoints
pip install -e .[test]
pytest                                   # enhetstester + ett live-test om servern svarar
python -m comfybench.bench --out rapport --seeds 2 --steps 1 2
```

Resultat: `rapport/resultat.csv`, `rapport/rapport.html` och alla bilder.

## Resultat (sd-turbo, CPU, 512×512)

Två seeds per fall, 15 körningar. Median per fall:

| Fall | Steg | Sek/bild | ΔE mot målfärg | Skärpa | Spridning mellan seeds (bitar av 256) |
|---|---|---|---|---|---|
| Röd sneaker | 1 | 22 | 14,7 | 311 | 118 |
| Röd sneaker | 2 | 30 | 15,0 | 312 | 117 |
| Grön flaska | 1 | 25 | 26,8 | 424 | 84 |
| Grön flaska | 2 | 29 | 28,1 | 424 | 84 |
| Blå mugg | 1 | 36 | 51,9 | 415 | 166 |
| Blå mugg | 2 | 39 | 51,5 | 417 | 167 |

- **Determinism:** samma seed två gånger gav SSIM 1,0000, alltså identisk bild.
- **img2img vid denoise 0,35:** SSIM 0,980 mot originalet, så produkten överlever en variant.
- **Två steg gav inget mätbart** jämfört med ett steg för sd-turbo, bara längre tid. Ett steg räcker.
- **Den blå muggen fick ΔE 52.** Jag tittade på bilderna: modellen lade muggen i ett hörn och lät
  träbordet fylla bilden, så den dominerande färgen blev bordets brun. Måttet fångade alltså ett
  kompositionsfel, men det visar också måttets gräns: utan en mask kan det inte skilja produkt från
  bakgrund när bakgrunden är färgad. Den gröna flaskan blev ljusare grön än målfärgen (ΔE 27).

## Begränsningar

- Körd på CPU utan GPU, så tiderna är höga. Måtten är desamma på GPU.
- ΔE mäter den dominerande färgen, inte var på bilden den sitter. En segmenteringsmask vore nästa steg.
- SSIM här är en global variant, inte den fönstrade från originalartikeln.
