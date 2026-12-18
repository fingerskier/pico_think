# pico_think
Embeddable AI model w/ online training

## Presups
* local inference/translation
* paradigm is translation rather than prediction, mayhaps prediction is a by-product of translating
* model encodes wisdom, knowledge is elsewhere (could be a tightly-coupled datastore)

## Arch Possibles
* Transformer
* Diffuser
* State-Space
* Vector store
* Knowledge graph

- the models (or sub-models) could pass fixed-size vectors to each other or the various datastores for knowledge retrieval


## Functionality
* input a chunk, its _language_ and the desired output _language_.
* output comes back in that language

## Training
* English -> Lean
* Lean -> English
* English -> <programming_language>
* <programming_language> -> English
* et cetera

- the content matters as much as having a quality translation matters as much as the content...


## Sleep

* Grafting
  * vectors are randomly sampled
  * search for highly similar vectors
  * create a new vectors by fusing the highly similar vectors
  * discard the original vectors
* Dreaming
  * vectors are randomly sampled
  * search for dissimilar vectors
  * create a new vector from the fusion of those vectors
  * retain the sampled vectors
