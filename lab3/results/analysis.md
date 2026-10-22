# ЛР3: аналіз запусків і тестова оцінка

## Перевірка хешу поділу

sha256 поточного split.csv: `148dad92de9a18670c177df9f8757aa6519fb0ea6d74a8ba723cfc4453f0a1bc` — збігається з `split_sha256` у всіх 7 run.json.

| Запуск | Коміт | Незакомічені зміни |
|---|---|---|
| scratch_seed1 | 9d4be553d18d73fe506ce2c887d5e763f1c923eb | ні |
| frozen_seed1 | 9d4be553d18d73fe506ce2c887d5e763f1c923eb | ні |
| frozen_seed2 | 9d4be553d18d73fe506ce2c887d5e763f1c923eb | ні |
| frozen_seed3 | 9d4be553d18d73fe506ce2c887d5e763f1c923eb | ні |
| unfreeze_seed1 | 9d4be553d18d73fe506ce2c887d5e763f1c923eb | ні |
| unfreeze_seed2 | 9d4be553d18d73fe506ce2c887d5e763f1c923eb | ні |
| unfreeze_seed3 | 9d4be553d18d73fe506ce2c887d5e763f1c923eb | ні |

## 3. Сім запусків

| # | Режим | Зерно | Втрата train, епоха 8 | macro-F1 validation, епоха 8 | Час навчання, с |
|---|---|---|---|---|---|
| 1 | scratch | 1 | 0.9908 | 0.3807 | 47.3 |
| 2 | frozen | 1 | 0.1655 | 0.8842 | 19.4 |
| 3 | frozen | 2 | 0.1757 | 0.8785 | 20.4 |
| 4 | frozen | 3 | 0.1896 | 0.8886 | 22.1 |
| 5 | unfreeze | 1 | 0.0627 | 0.8888 | 30.2 |
| 6 | unfreeze | 2 | 0.1089 | 0.8884 | 27.8 |
| 7 | unfreeze | 3 | 0.1321 | 0.8906 | 23.6 |

Пристрій навчання: Apple MPS (arm64, arm).

![Криві навчання](runs_curves.png)

## 4. Розклад ефектів

| Величина | Значення |
|---|---|
| F_scratch,1 | 0.3807 |
| F̄_frozen | 0.8838 |
| R_frozen | 0.0101 |
| F̄_unfreeze | 0.8893 |
| R_unfreeze | 0.0022 |
| R = max(R_frozen, R_unfreeze) | 0.0101 |
| Δpre = F̄_frozen − F_scratch,1 | 0.5031 |
| Висновок для Δpre | ефект вартий перевірки, але не доведений |
| Δunf = F̄_unfreeze − F̄_frozen | 0.0055 |
| Висновок для Δunf | не відрізняється від розкиду |

Перевірка суми: Δpre + Δunf = 0.5031 + 0.0055 = 0.5086 = F̄_unfreeze − F_scratch,1 = 0.5086.

## 5. Вибір і тестова оцінка

Середні F на validation за режимами: scratch = 0.3807, frozen = 0.8838, unfreeze = 0.8893.
Вибір за журналами: **unfreeze, зерно 3** (F validation = 0.8906); `lab3_model.pt` містить той самий режим і зерно.
macro-F1 зі збережених `val_logits.npy` = 0.8906 — збігається з `final_val_macro_f1`.

|Δunf| ≤ R: вибір між frozen і unfreeze вирішив розкид між зернами, а не доведена перевага режиму.

| Величина | Значення |
|---|---|
| macro-F1 test | 0.8795 |
| macro-F1 validation вибраного запуску | 0.8906 |
| Різниця test − validation | -0.0111 |
| Точність p (accuracy) test | 0.8775 |
| Стандартна похибка √(p(1−p)/n), n = 1502 | 0.0085 |

### Матриця плутанини

Рядки — справжній клас, стовпці — передбачений.

| справжній \ передбачений | buildings | forest | glacier | mountain | sea | street |
|---|---|---|---|---|---|---|
| buildings | 200 | 0 | 1 | 1 | 1 | 16 |
| forest | 0 | 235 | 0 | 0 | 0 | 2 |
| glacier | 3 | 0 | 193 | 72 | 8 | 1 |
| mountain | 1 | 0 | 21 | 238 | 3 | 0 |
| sea | 1 | 2 | 1 | 8 | 242 | 1 |
| street | 37 | 2 | 0 | 1 | 1 | 210 |

![Матриця плутанини](confusion_test.png)

### П'ять характерних помилок

| Файл | Справжній клас | Передбачений клас | Імовірність передбаченого класу | Кількість таких помилок у test |
|---|---|---|---|---|
| 20164.jpg | glacier | mountain | 0.5861 | 72 |
| 20163.jpg | street | buildings | 0.9864 | 37 |
| 20320.jpg | mountain | glacier | 0.9992 | 21 |
| 20246.jpg | buildings | street | 0.9998 | 16 |
| 20383.jpg | glacier | sea | 0.6830 | 8 |

![Характерні помилки](test_errors.png)
