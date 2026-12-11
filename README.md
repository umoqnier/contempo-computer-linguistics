# contempo-computer-linguistics
Repositorio de la clase Aproximaciones Contemporaneas a la Linguistica Computacional impartida en el posgrado de Lingüística aplicada 2027-1

## Proyecto final: normalización ortográfica del otomí con LoRA

- Guía para correr los experimentos end-to-end: [`proyecto/README.md`](proyecto/README.md)
- Plan único del proyecto: [`proyecto/docs/PLAN.md`](proyecto/docs/PLAN.md)
- Memoria del proyecto: [`MEMORIA.md`](MEMORIA.md) · [PDF](MEMORIA.pdf)
- Bibliografía: [`bibliografia.bib`](bibliografia.bib)
- Modelo publicado: https://huggingface.co/ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b
- Registro del estudio científico previo a este proyecto: [`.science/`](.science/)

Para regenerar el PDF desde la raíz del repositorio (requiere Pandoc y XeLaTeX):

```sh
pandoc MEMORIA.md \
  --citeproc \
  --bibliography=bibliografia.bib \
  --metadata=lang:es-ES \
  --metadata=reference-section-title:Referencias \
  --pdf-engine=xelatex \
  -V geometry:margin=2cm \
  -o MEMORIA.pdf
```
