# Ziwago — ночной исследовательский отчёт

Дата формирования: 2026-12-08T22:40:08.879965+00:00

Маркеры модельных разрешений: 8/10.

## Выполнение и наблюдения

### capacity_a: PASS

**last**
- heldout: 29/64; NLL=1.3675426697359057; eventful=64.
- reserved: 29/64; NLL=1.3689800628505973; eventful=64.

**window**
- heldout: 50/64; NLL=1.1117996602948608; eventful=64.
- reserved: 47/64; NLL=1.1162692098942295; eventful=64.

### capacity_b: PASS

**last**
- heldout: 17/64; NLL=1.3751400635946258; eventful=64.
- reserved: 18/64; NLL=1.3666364349260682; eventful=64.

**window**
- heldout: 58/64; NLL=1.0762756224754289; eventful=64.
- reserved: 57/64; NLL=1.0740023200375517; eventful=64.

### language_a: PASS

**window_W**
- updates=144; Z-path=0.0000000; max relative credit error=3.06e-07.
- epoch 0, train: 29/36, NLL=1.983609787450214; free generation 6/12; gained/lost=0/0.
- epoch 0, adapt: 11/18, NLL=1.9985280931553875; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 11/18, NLL=2.0289186982177783; free generation 1/6; gained/lost=0/0.
- epoch 4, train: 12/36, NLL=1.7952491015070053; free generation 0/12; gained/lost=0/17.
- epoch 4, adapt: 6/18, NLL=1.8189262936252584; free generation 0/6; gained/lost=0/5.
- epoch 4, test: 6/18, NLL=1.8438938407524184; free generation 0/6; gained/lost=0/5.

**center_W**
- updates=144; Z-path=0.0000000; max relative credit error=1.83e-07.
- epoch 0, train: 29/36, NLL=2.0435001815055696; free generation 6/12; gained/lost=0/0.
- epoch 0, adapt: 10/18, NLL=2.058020679124484; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 12/18, NLL=2.0908857289502536; free generation 2/6; gained/lost=0/0.
- epoch 4, train: 28/36, NLL=2.0143823506116934; free generation 6/12; gained/lost=1/2.
- epoch 4, adapt: 10/18, NLL=2.032616388451512; free generation 2/6; gained/lost=0/0.
- epoch 4, test: 11/18, NLL=2.068816976354775; free generation 1/6; gained/lost=0/1.

**center_WZ**
- updates=144; Z-path=0.1280000; max relative credit error=2.05e-07.
- epoch 0, train: 29/36, NLL=2.0435001815055696; free generation 6/12; gained/lost=0/0.
- epoch 0, adapt: 10/18, NLL=2.058020679124484; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 12/18, NLL=2.0908857289502536; free generation 2/6; gained/lost=0/0.
- epoch 4, train: 28/36, NLL=2.004190170896944; free generation 6/12; gained/lost=1/2.
- epoch 4, adapt: 10/18, NLL=2.0225926325181813; free generation 2/6; gained/lost=0/0.
- epoch 4, test: 12/18, NLL=2.0595072902268536; free generation 2/6; gained/lost=0/0.

### language_b: PASS

**window_W**
- updates=144; Z-path=0.0000000; max relative credit error=2.14e-07.
- epoch 0, train: 27/36, NLL=2.0074740532834703; free generation 5/12; gained/lost=0/0.
- epoch 0, adapt: 12/18, NLL=2.0572242720024128; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 10/18, NLL=2.0885321935835717; free generation 1/6; gained/lost=0/0.
- epoch 4, train: 12/36, NLL=1.816298858388793; free generation 0/12; gained/lost=0/15.
- epoch 4, adapt: 6/18, NLL=1.8660598276812261; free generation 0/6; gained/lost=0/6.
- epoch 4, test: 6/18, NLL=1.9062187766109828; free generation 0/6; gained/lost=0/4.

**center_W**
- updates=144; Z-path=0.0000000; max relative credit error=1.62e-07.
- epoch 0, train: 31/36, NLL=2.068295902378599; free generation 7/12; gained/lost=0/0.
- epoch 0, adapt: 12/18, NLL=2.1183934750842477; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 9/18, NLL=2.148969884238803; free generation 1/6; gained/lost=0/0.
- epoch 4, train: 31/36, NLL=2.0398079592336567; free generation 7/12; gained/lost=0/0.
- epoch 4, adapt: 11/18, NLL=2.0943879172634845; free generation 2/6; gained/lost=0/1.
- epoch 4, test: 8/18, NLL=2.1261936263764767; free generation 1/6; gained/lost=0/1.

**center_WZ**
- updates=144; Z-path=0.1280000; max relative credit error=1.97e-07.
- epoch 0, train: 31/36, NLL=2.068295902378599; free generation 7/12; gained/lost=0/0.
- epoch 0, adapt: 12/18, NLL=2.1183934750842477; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 9/18, NLL=2.148969884238803; free generation 1/6; gained/lost=0/0.
- epoch 4, train: 30/36, NLL=2.024876591030944; free generation 6/12; gained/lost=0/1.
- epoch 4, adapt: 12/18, NLL=2.0805593618610723; free generation 2/6; gained/lost=0/0.
- epoch 4, test: 8/18, NLL=2.115267364096038; free generation 1/6; gained/lost=0/1.

### cold_a: PASS

**cold_window**
- updates=144; Z-path=0.0000000; max relative credit error=9.72e-07.
- epoch 0, train: 2/36, NLL=2.302585092994046; free generation 0/12; gained/lost=0/0.
- epoch 0, adapt: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 0, test: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 4, train: 12/36, NLL=2.042828852993608; free generation 0/12; gained/lost=12/2.
- epoch 4, adapt: 6/18, NLL=2.048294361906381; free generation 0/6; gained/lost=6/1.
- epoch 4, test: 6/18, NLL=2.0500658678634003; free generation 0/6; gained/lost=6/1.

**cold_center**
- updates=144; Z-path=0.0000000; max relative credit error=1.91e-07.
- epoch 0, train: 2/36, NLL=2.302585092994046; free generation 0/12; gained/lost=0/0.
- epoch 0, adapt: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 0, test: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 4, train: 21/36, NLL=2.267788913962533; free generation 2/12; gained/lost=20/1.
- epoch 4, adapt: 9/18, NLL=2.271872971597789; free generation 2/6; gained/lost=8/0.
- epoch 4, test: 7/18, NLL=2.2762324577324; free generation 1/6; gained/lost=6/0.

**cold_window_balanced**
- updates=144; Z-path=0.0000000; max relative credit error=1.62e-07.
- epoch 0, train: 2/36, NLL=2.302585092994046; free generation 0/12; gained/lost=0/0.
- epoch 0, adapt: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 0, test: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 4, train: 11/36, NLL=2.2636828897424666; free generation 0/12; gained/lost=11/2.
- epoch 4, adapt: 7/18, NLL=2.271980000865103; free generation 1/6; gained/lost=7/1.
- epoch 4, test: 3/18, NLL=2.2760964906961707; free generation 0/6; gained/lost=3/1.

### cold_b: PASS

**cold_window**
- updates=144; Z-path=0.0000000; max relative credit error=4.66e-07.
- epoch 0, train: 2/36, NLL=2.302585092994046; free generation 0/12; gained/lost=0/0.
- epoch 0, adapt: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 0, test: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 4, train: 12/36, NLL=2.041640560558163; free generation 0/12; gained/lost=12/2.
- epoch 4, adapt: 6/18, NLL=2.0457996742710356; free generation 0/6; gained/lost=6/1.
- epoch 4, test: 6/18, NLL=2.0495605513109445; free generation 0/6; gained/lost=6/1.

**cold_center**
- updates=144; Z-path=0.0000000; max relative credit error=2.28e-07.
- epoch 0, train: 2/36, NLL=2.302585092994046; free generation 0/12; gained/lost=0/0.
- epoch 0, adapt: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 0, test: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 4, train: 12/36, NLL=2.268569502627865; free generation 0/12; gained/lost=11/1.
- epoch 4, adapt: 4/18, NLL=2.273766502720026; free generation 0/6; gained/lost=4/1.
- epoch 4, test: 2/18, NLL=2.27515391126164; free generation 0/6; gained/lost=2/1.

**cold_window_balanced**
- updates=144; Z-path=0.0000000; max relative credit error=1.61e-07.
- epoch 0, train: 2/36, NLL=2.302585092994046; free generation 0/12; gained/lost=0/0.
- epoch 0, adapt: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 0, test: 1/18, NLL=2.302585092994045; free generation 0/6; gained/lost=0/0.
- epoch 4, train: 9/36, NLL=2.2567017641275657; free generation 0/12; gained/lost=9/2.
- epoch 4, adapt: 2/18, NLL=2.2637351764595106; free generation 0/6; gained/lost=2/1.
- epoch 4, test: 0/18, NLL=2.266300094180202; free generation 0/6; gained/lost=0/1.

### retention_a: PASS

**new_only**
- updates=36; Z-path=0.0000000; max relative credit error=1.35e-07.
- epoch 0, train: 28/36, NLL=2.0143823506116934; free generation 6/12; gained/lost=0/0.
- epoch 0, adapt: 10/18, NLL=2.032616388451512; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 11/18, NLL=2.068816976354775; free generation 1/6; gained/lost=0/0.
- epoch 2, train: 27/36, NLL=2.0081944984889106; free generation 5/12; gained/lost=0/1.
- epoch 2, adapt: 10/18, NLL=2.0231607062917245; free generation 2/6; gained/lost=0/0.
- epoch 2, test: 12/18, NLL=2.0637250626711205; free generation 2/6; gained/lost=1/0.

**new_plus_replay**
- updates=72; Z-path=0.0000000; max relative credit error=1.76e-07.
- epoch 0, train: 28/36, NLL=2.0143823506116934; free generation 6/12; gained/lost=0/0.
- epoch 0, adapt: 10/18, NLL=2.032616388451512; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 11/18, NLL=2.068816976354775; free generation 1/6; gained/lost=0/0.
- epoch 2, train: 26/36, NLL=2.0012173636935673; free generation 4/12; gained/lost=0/2.
- epoch 2, adapt: 10/18, NLL=2.01717427533914; free generation 2/6; gained/lost=0/0.
- epoch 2, test: 11/18, NLL=2.0572448511574564; free generation 1/6; gained/lost=0/0.

### retention_b: PASS

**new_only**
- updates=36; Z-path=0.0000000; max relative credit error=1.42e-07.
- epoch 0, train: 31/36, NLL=2.0398079592336567; free generation 7/12; gained/lost=0/0.
- epoch 0, adapt: 11/18, NLL=2.0943879172634845; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 8/18, NLL=2.1261936263764767; free generation 1/6; gained/lost=0/0.
- epoch 2, train: 31/36, NLL=2.034111394169972; free generation 7/12; gained/lost=0/0.
- epoch 2, adapt: 11/18, NLL=2.087105456148119; free generation 2/6; gained/lost=0/0.
- epoch 2, test: 7/18, NLL=2.121147812384253; free generation 0/6; gained/lost=0/1.

**new_plus_replay**
- updates=72; Z-path=0.0000000; max relative credit error=1.98e-07.
- epoch 0, train: 31/36, NLL=2.0398079592336567; free generation 7/12; gained/lost=0/0.
- epoch 0, adapt: 11/18, NLL=2.0943879172634845; free generation 2/6; gained/lost=0/0.
- epoch 0, test: 8/18, NLL=2.1261936263764767; free generation 1/6; gained/lost=0/0.
- epoch 2, train: 30/36, NLL=2.0270570242820596; free generation 6/12; gained/lost=1/2.
- epoch 2, adapt: 11/18, NLL=2.0810530677104624; free generation 2/6; gained/lost=0/0.
- epoch 2, test: 7/18, NLL=2.114965493493364; free generation 0/6; gained/lost=0/1.


## Решение агента (заполнить вручную после просмотра raw)

1. Где впервые теряется необходимая информация?
2. Какая ветвь даёт полезное улучшение на adapt, что показывает нетронутая test?
3. Какие изменения подготовлены для утреннего решающего эксперимента?
4. Какие ограничения/ошибки остались?
5. Точный путь к lab-only diff и команда следующего эксперимента.

Production не считать изменённым или улучшенным по итогам лаборатории. Не утверждать автономное самообучение.
