# comfybench

Ett benchmark-labb för ComfyUI. Det kör en matris av produktprompter × seeds × antal steg genom
ComfyUI:s HTTP-API, mäter varje bild och skriver en rapport. Tanken är att kunna jämföra modeller,
samplers och inställningar för produktbilder med siffror i stället för magkänsla.

```bash
pip install -e ".[test]"
comfybench check                                   # validerar arbetsflödena
comfybench run --config bench.json --out report    # kräver en ComfyUI-server
```

Resultatet hamnar i `report/`: varje bild, `results.csv` och `report.html`.

## Vad som mäts

| Mått | Hur | Varför |
|---|---|---|
| **Färgtrohet** | ΔE (CIE76) mellan produktens färg och målfärgen i Lab | En röd sko som blir vinröd är fel produkt. Under ~2 syns ingen skillnad, över ~10 är det en annan nyans. |
| **Täckning** | Andel av bilden som är produkten | Fångar bilder där bakgrunden tar över. |
| **Skärpa** | Varians av Laplace-filtrerad gråskala | Suddiga bilder vid för få steg. |
| **Determinism** | SSIM mellan två körningar med samma seed | Ett produktionsflöde måste gå att återskapa. |
| **Spridning** | Största Hamming-avståndet mellan perceptuella hashar för olika seeds | Hur mycket kompositionen varierar. |
| **Produkttrohet i img2img** | SSIM mellan original och variant vid låg denoise | Hur mycket av produkten som överlever en variant. |
| **Tid** | Från `/prompt` till färdig bild | Kostnad per bild. |

### Att hitta produkten var det svåra

Färgen ska mätas på produkten, inte på bakgrunden. Två försök som inte höll:

1. *Allt som skiljer sig från kantens färg är produkt.* Föll på vinjettering: en studiobild som är
   mörkare i kanterna fick den ljusa mitten räknad som produkt (ΔE 82 för en röd sko).
2. *Den färg som rör kanten minst är produkt.* Föll när produkten står i ett hörn: en mugg som
   nuddar bildkanten förlorade mot bordet.

Det som används nu: de färgstarka pixlarna klustras, och kluster med liknande nyans slås ihop, så
ljust och mörkt trä blir en grupp och en produkt i ljus och skugga blir en. Äger en grupp de flesta
färgstarka kantpixlarna är det en färgad bakgrund, och produkten är den största av de andra.
Gråa och vita produkter saknar färgstarka pixlar och jämförs i stället mot kantens färg. Båda
felfallen finns som regressionstester.

Begränsning: en närbild där produkten fyller nästan hela bilden och kanterna kan tolkas som
bakgrund. Då är en segmenteringsmodell rätt verktyg.

## Konfiguration

`bench.json` beskriver vad som körs. Allt valideras innan något skickas till servern: namn får bara
innehålla `[a-z0-9_-]` eftersom de blir filnamn, checkpoint måste vara ett rent filnamn, och storlek,
steg och denoise måste ligga inom rimliga gränser.

```json
{
  "seeds": [0, 1],
  "steps": [1, 2],
  "cases": [
    { "name": "red-sneaker", "prompt": "studio product photo of a red sneaker…", "color": "#c8102e" }
  ]
}
```

## Resultat (sd-turbo på CPU, 512×512)

Två seeds per fall och 1 eller 2 steg, 15 körningar totalt. Median per fall:

| Fall | Steg | Sek/bild | ΔE | Täckning | Skärpa | Spridning (bitar av 256) |
|---|---|---|---|---|---|---|
| Röd sneaker | 1 | 26 | 12,4 | 16 % | 311 | 118 |
| Röd sneaker | 2 | 29 | 12,3 | 16 % | 312 | 117 |
| Grön flaska | 1 | 26 | 10,8 | 22 % | 424 | 84 |
| Grön flaska | 2 | 31 | 10,8 | 22 % | 424 | 84 |
| Blå mugg | 1 | 24 | 35,0 | 9 % | 415 | 166 |
| Blå mugg | 2 | 33 | 36,0 | 8 % | 417 | 167 |

![Bilder överst, det som mätts som produkt underst](docs/exempel.jpg)

Vad det säger:

- **Samma seed gav exakt samma bild** (SSIM 1,0000). Flödet går att återskapa.
- **img2img med denoise 0,35** gav SSIM 0,98 mot originalet, så produkten överlever en variant.
- **Två steg gav inget** för sd-turbo, bara längre tid. Ett steg räcker för den här modellen.
- **Muggen blev fel färg.** Modellen gjorde den ljusare och gråare blå än `#1f4e9c` och lade den i
  ett hörn, så att den bara tar 8–9 % av bilden. Det är just den sortens
  fel som ett benchmark ska fånga innan bilderna används.
- Skon och flaskan hamnar runt ΔE 10–12: rätt färg, men en synligt annan nyans än målfärgen.

Körd på CPU utan GPU, därav tiderna. Måtten är desamma på GPU.

## Tester

46 tester. De flesta kör mot en liten falsk ComfyUI-server i testerna (`tests/conftest.py`), så
klienten, felhanteringen och hela körningen testas i CI utan GPU. Ett test körs mot en riktig server
när den är igång.

## Struktur

| Fil | Innehåll |
|---|---|
| `comfybench/workflow.py` | Bygger och validerar grafer i ComfyUI:s API-format |
| `comfybench/client.py` | HTTP-klient: kö, väntan, hämtning, uppladdning med tydliga fel |
| `comfybench/metrics.py` | Måtten ovan, i ren numpy |
| `comfybench/runner.py` | Kör matrisen och samlar resultaten |
| `comfybench/report.py` | CSV och HTML (allt escapas) |
| `comfybench/workflows/` | `txt2img_turbo.json` och `img2img_turbo.json` |
