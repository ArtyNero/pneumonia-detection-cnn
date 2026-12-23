
# Detectarea pneumoniei din radiografii toracice folosind CNN

**Disciplina:** I.M.A.  
**Program de master:** Inginerie Software

## 1. Descrierea proiectului

Scopul proiectului este clasificarea radiografiilor toracice în două categorii: NORMAL și PNEUMONIA, folosind rețele neuronale convoluționale (CNN).

În cadrul proiectului au fost implementate și comparate trei modele:

- Custom CNN – rețea neuronală antrenată de la zero.
- ResNet18 Standard – model preantrenat pe ImageNet, adaptat prin Transfer Learning și Fine-Tuning.
- ResNet18 Weighted – model antrenat folosind Weighted Cross-Entropy.

Au fost implementate și analizate următoarele extensii:

- Grad-CAM pentru interpretarea predicțiilor.
- Weighted Cross-Entropy pentru tratarea dezechilibrului dintre clase.
- Test-Time Augmentation (TTA) pentru evaluarea efectului augmentării la inferență.

## 2. Dataset

Datasetul utilizat este disponibil pe Kaggle:

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

Datasetul original conține 5.856 de imagini. În urma analizei datelor au fost eliminate 32 de copii redundante, rezultând 5.824 de imagini unice.

Pentru reducerea riscului de data leakage, imaginile au fost repartizate în seturile de antrenare, validare și testare pe baza grupurilor identificate din denumirile fișierelor.

### Distribuția finală

| Set | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Antrenare | 1112 | 3055 | 4167 |
| Validare | 216 | 571 | 787 |
| Testare | 251 | 619 | 870 |
| Total | 1579 | 4245 | 5824 |

## 3. Tehnologii utilizate

- Python
- PyTorch
- Torchvision
- Google Colab
- KaggleHub
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- pytorch-grad-cam (versiunea 1.5.7)

Experimentele originale au fost realizate pe un accelerator NVIDIA Tesla T4, utilizând PyTorch 2.14.1+cu130.

## 4. Instrucțiuni de executare

### Pasul 1 – Deschiderea notebook-ului

Notebook-ul principal este disponibil aici:

[Notebook Jupyter](notebooks/Pneumonia_Detection_CNN.ipynb)

[Deschide în Google Colab](https://colab.research.google.com/github/ArtyNero/pneumonia-detection-cnn/blob/main/notebooks/Pneumonia_Detection_CNN.ipynb)

### Pasul 2 – Configurarea GPU

În Google Colab, accesează meniul Runtime, selectează Change runtime type și alege un accelerator GPU, de exemplu Tesla T4.

### Pasul 3 – Configurarea modului de executare

În secțiunea Project Directory Configuration există variabila:

```python
RUN_TRAINING = False
```

Sunt disponibile două moduri de executare:

- `RUN_TRAINING = True` – antrenează modelele sau continuă o antrenare întreruptă, dacă există checkpoint-uri compatibile.
- `RUN_TRAINING = False` – încarcă modelele deja antrenate și istoricul acestora, fără a repeta antrenarea.

Pentru prima executare, dacă nu există checkpoint-uri salvate, variabila trebuie setată la `True`.

Pentru reproducerea independentă a experimentului de la zero, se recomandă utilizarea unui director de proiect nou și gol.

### Pasul 4 – Executarea notebook-ului

1. Rulează celulele în ordine, de sus în jos.
2. Autorizează conectarea propriului Google Drive.
3. Datasetul este descărcat automat prin KaggleHub.
4. Sunt executate analiza, curățarea și împărțirea datasetului.
5. Modelele sunt antrenate sau restaurate, în funcție de modul selectat.
6. Sunt calculate metricile și sunt generate graficele experimentale.

Rezultatele sunt salvate implicit în directorul:

`/content/drive/MyDrive/Pneumonia_Detection_CNN`

Acesta conține checkpoint-urile, istoricul antrenărilor, metricile și graficele.

Checkpoint-urile originale nu sunt incluse în repository. Pentru utilizarea modului de restaurare, acestea trebuie să existe în directorul configurat.

## 5. Configurația experimentelor

| Parametru | Custom CNN | ResNet18 Standard | ResNet18 Weighted |
|---|---|---|---|
| Dimensiune imagine | 224 × 224 | 224 × 224 | 224 × 224 |
| Batch size | 32 | 32 | 32 |
| Learning rate | 0.001 | 0.0001 | 0.0001 |
| Optimizator | AdamW | AdamW | AdamW |
| Weight decay | 0.0001 | 0.0001 | 0.0001 |
| Epoci maxime | 25 | 25 | 25 |
| Early stopping patience | 5 | 5 | 5 |
| Dropout | 0.3 | 0.3 | 0.3 |
| Random seed | 42 | 42 | 42 |
| Funcție de pierdere | Cross-Entropy | Cross-Entropy | Weighted Cross-Entropy |

Cel mai bun checkpoint este selectat pe baza scorului Macro F1 obținut pe setul de validare.

## 6. Durata antrenării

| Model | Epoci efectuate | Cea mai bună epocă | Durată |
|---|---:|---:|---:|
| Custom CNN | 25 | 23 | 23,38 min |
| ResNet18 Standard | 13 | 8 | 15,81 min |
| ResNet18 Weighted | 6 | 1 | 5,69 min |

Durata cumulată a celor trei antrenări a fost de aproximativ 44,87 minute pe GPU, fără descărcarea și preprocesarea datasetului.

## 7. Rezultatele experimentale

Toate configurațiile au fost evaluate folosind același set de testare, format din 870 de imagini.

| Configurație | Accuracy | Macro F1 | Sensitivity | Specificity | FN | FP |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 95,98% | 95,13% | 96,77% | 94,02% | 20 | 15 |
| ResNet18 Standard | 98,16% | 97,75% | 99,03% | 96,02% | 6 | 10 |
| ResNet18 Weighted | 96,67% | 95,92% | 98,06% | 93,23% | 12 | 17 |
| ResNet18 Standard + TTA | 98,16% | 97,74% | 99,35% | 95,22% | 4 | 12 |
| ResNet18 Weighted + TTA | 96,78% | 96,04% | 98,38% | 92,83% | 10 | 18 |

ResNet18 Standard a obținut cel mai bun scor Macro F1 pe setul de testare.

ResNet18 Weighted a obținut cel mai bun scor Macro F1 pe validare, însă ponderarea claselor nu a îmbunătățit performanța finală pe test.

Aplicarea TTA pentru ResNet18 Standard a redus numărul predicțiilor fals negative de la 6 la 4, dar a crescut numărul predicțiilor fals pozitive de la 10 la 12.

## 8. Interpretarea rezultatelor prin Grad-CAM

Grad-CAM a fost implementat pentru vizualizarea regiunilor care contribuie la predicțiile modelului ResNet18.

Implementarea a fost verificată prin comparație cu biblioteca pytorch-grad-cam, versiunea 1.5.7.

Rezultatele au evidențiat hărți de activare aproape identice numeric pentru cele patru exemple analizate.

## 9. Documentație și rezultate

Repository-ul include notebook-ul experimental și raportul tehnic. Graficele și metricile experimentale sunt organizate în directoarele `figures` și `metrics`.

[Raport tehnic](Raport_Tehnic_Pneumonia.pdf)

## 10. Limitări

- Experimentele au fost realizate folosind un singur dataset.
- Datasetul conține radiografii pediatrice.
- Identificatorii de grup au fost deduși din denumirile fișierelor.
- Antrenările au fost realizate folosind un singur seed.
- Nu a fost realizată o evaluare pe un dataset extern.
- Analiza Grad-CAM este calitativă și nu demonstrează corectitudinea medicală a regiunilor evidențiate.
- Evaluările extensiilor pe test sunt exploratorii, deoarece rezultatele inițiale ale modelelor de bază erau deja cunoscute.

Proiectul are scop academic și nu este destinat utilizării ca instrument de diagnostic medical.

## 11. Referințe

- [Chest X-Ray Images (Pneumonia) – Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://arxiv.org/abs/1610.02391)
- [Better Aggregation in Test-Time Augmentation](https://openaccess.thecvf.com/content/ICCV2021/html/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.html)
- [PyTorch](https://pytorch.org/)
- [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)
