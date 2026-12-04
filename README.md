# [FR(AI)L](https://sciproj.ptcris.pt/176786PRJ): Intelligent decision support system for FRAILty assessment in the elderly population


[![Download Latest Release](https://img.shields.io/badge/Download-v0.1-blue?style=for-the-badge&logo=github)](https://github.com/tiagonob80/FRAIL-public/releases/tag/v0.1)

This repository contains the code developed in the [FRAIL project](https://doi.org/10.54499/2024.07266.IACDC) and the decision support tool. 

Once downloaded/opened, the platform allows users to perform outcome predictions using the ML models developed for elderly individuals. The predictive models here implemented are described in this [preprint](https://www.medrxiv.org/content/10.64898/2026.03.13.26347338v1).

![FRAIL Welcome](frail_welcome.png)  
![FRAIL Prediction](frail_prediction.png)



## Reproducing the analyses

The analysis code is in [FRAIL-AECD](FRAIL-AECD). See [FRAIL-AECD/README.md](FRAIL-AECD/README.md) for the execution order (notebooks 02-07, 08/09, `scripts/rebuild_text_features.py`, then 11a-11d) and for how preprocessing and evaluation avoid data leakage.

## Developed at

-   FR(AI)L is developed and maintaned at NOVA School of Science and Technology, Universidade NOVA de Lisboa.

*Authors:* [Henrique Anjos], [Rafael Costa](https://github.com/r-costa), Tiago dos Santos, Tiago Nobrega, José Pedreira, [Rui Henriques](http://web.ist.utl.pt/rmch/) (INESC-ID), Rui Oliveira, José Pinto, Daniel M. Gonçalves (FADEUP), Rui Baptista (CMVN Famalicão)

<p float="left">
  <img src="nova_id_logo.png" width="200" />
</p>
