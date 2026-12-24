Ниже — синтез frontier-решений и полная реализационная спецификация **Ziwago v2.0 (Frontier)**. Она сохраняет ключевые гарантии `v1.0`: строгая причинность `t -> t+1`, отсутствие post-hoc repair, воспроизводимость и локальное обучение, но заменяет плоский FSM, бинарное списание и случайные проекции на дифференцируемый стек, VSA/SSM-память, непрерывную семантическую динамику и двухбанковую retrieval-архитектуру. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/2174081498/d07f6577-c750-4155-b8f8-88ae13d6835f/protokol.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Checksum-Mode=ENABLED&X-Amz-Credential=ASIA2F3EMEYEXURJR5IH%2F20261117%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20261117T033844Z&X-Amz-Expires=1594&X-Amz-Security-Token=IQoJb3JpZ2luX2VjEBQaCXVzLWVhc3QtMSJIMEYCIQCy7iqjjqg8qIEjMqxKMmAn9gmUC6nSXFdP1lw79hcRugIhAObLTgFmTLAcyfApHp3JZQexysgZQnEOmdukSXz5zjGvKokFCNz%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEQARoMNjk5NzUzMzA5NzA1IgxMKAuyP1y33VzIQjUq3QSvuE784eDu7Ds8jmZyOlEEwgJz1b7G8xFQ3luQZCsKprwCT2D%2FSv%2BwAenvcRcsYAow5QBqisJ4VNmIFqGKkn6Hzab1gCb0Kt5FVB71Sw%2BEItY2BeX6p2a5vswBmthA7Rshgh9SqcBw2aK2C7QGn74zzTL900hMQmL6KxtBT20WLCul8BlOKpOrdIQV3NCv3mJQbtzy3MuBiL3IGXqPS9sMMUiP692OzzJukWOo2g198B34e9BBQ4Hn0N%2BRBsJf2%2B8Q%2FpgZxWWLZ156RDD0RnGLSQTxs%2FwHLAZ%2BkAH2VBqal4kgnDowDgQkUGP9WBAXl6grRbuXhoP9LxN60ebKFDM2pYvoFvVJJej7iXNWT7wXRFTXMOsYhARTWoVMtdVyaOanl1L%2BnKMmeoBYzDccf8odoMK7BU2VFgjY1DMuNFy5xv%2Bg3quvabRmTDHVqXrwhA1NsmlnMsCwDdlrvReMqPt%2B0RX%2Bo4VSEQeCEND9ehJZQ3RzUiaIeHVd%2BDzj3cYndrjxWD%2FU0vwHcnqjWPIwMgJZlrAnFZzbSo2RsmUmt4P5BD17xrfa22nWjLA0skVLRe02DZm6C%2Bu9FtoNIhbEKOobE5EvZjbRckDonWqz%2BoocPeepuJ6leNoVvVho3F5sUsbR6iMaXtj92s9JTj%2Fb5b2P6wq3E7EhBod%2BgNxq7wJifPlZC4EpGv307mAPzg%2B7OyakkXB4oQ%2BjhVNNMN%2FOdJhBQJk%2FXu1xfqtP6AqhKZqTq8IKfXym80jhgu%2FioewRQHNoYSpxyUmkR%2BDF%2Fnn91Vp3LzQQ%2B6MzbOG3Tss%2BqjCrie%2FXBjqXAYNOogktYveSNqJmPVFrOoiC4UApqkssDYg%2BD8c4FrezakCwP%2Bcb%2FMb0K8Bsw6hdyKu0mnvQvavNiWMhXZ5xjRTAtEv4suhrMXye%2BlX8DD2Vs41%2BAK4hLMHTZE1BCtKIBQ1xmvnszgUCibfurSQ5O%2BQHXlLqpRrv9zXO9e8ZUYqCNUGhguP2K%2B56rjflDNgRd6rASEex2dU%3D&X-Amz-SignedHeaders=host&x-id=GetObject&X-Amz-Signature=1ec93f7c0c12782821e42c35e51ada770d8e43d868f8ee6772b8246c3d4b282c)

***

# ЧАСТЬ I. Матрица инноваций

## Фронт 1. Дифференцируемые автоматы

**Ключевые работы**

| Работа | Авторы, год | Идея |
|---|---|---|
| *Neuro-Symbolic Language Modeling with Automaton-augmented Retrieval* (RetoMaton), arXiv:2201.12431 | Alon, Neubig, Xu, He, Roth, Sengupta, 2022 | Строит WFA над datastore: состояния — кластеры примеров, рёбра — указатели между последовательными записями; переходы взвешиваются динамически по близости скрытых состояний.  [arxiv](https://arxiv.org/html/2201.12431v2) |
| *Local RetoMaton: Rethinking Reasoning in LLMs…*, arXiv:2508.19271 | 2025 | Развивает neuro-symbolic retrieval через детерминированные графовые переходы и локальные symbolic-структуры поверх embedding-памяти.  [arxiv](https://arxiv.org/html/2508.19271) |
| *SynCode: LLM Generation with Grammar Augmentation*, arXiv:2403.01632 | Ugare, Suresh, Kang, Misailovic, 2024 | Инкрементальный парсер вычисляет допустимые следующие токены и строит маску словаря; поддерживает пошаговый constrained decoding.  [arxiv](https://arxiv.org/html/2403.01632v3) |

**Математика RetoMaton.** Автомат задаётся как \(A=(Q,\Sigma,q_0,\delta,\phi)\), где \(Q\) — кластеры записей datastore, \(\Sigma\) — словарь, \(\delta\) — многозначные переходы, а \(\phi(q,h_t,w)\) — вес перехода. Для состояния \(q\), контекста \(h_t\) и токена \(w\):

\[
\phi(q,h_t,w)
=
\sum_{i\in q:\,w_i=w}
\exp\left(-\|h_t-h_i\|_2^2\right),
\qquad
p_{\mathrm{auto}}(w\mid h_t)
=
\frac{\sum_{q\in\mathcal S_t}\phi(q,h_t,w)}
{\sum_{w'}\sum_{q\in\mathcal S_t}\phi(q,h_t,w')}.
\]

RetoMaton интерполирует это распределение с базовой LM:

\[
p(w\mid h_t)
=
\lambda p_{\mathrm{LM}}(w\mid h_t)
+
(1-\lambda)p_{\mathrm{auto}}(w\mid h_t),
\qquad \lambda\in[0,1].
\]

Такой подход сокращает число nearest-neighbor поисков до 83% без потери perplexity относительно kNN-LM. [arxiv](https://arxiv.org/html/2201.12431v2)

**Выбор для Ziwago v2.0.** Используем **взвешенный pushdown-автомат (W-PDA)**, а не только WFA: WFA сохраняет интерпретируемую маршрутизацию retrieval, а стек добавляет вложенность relative clauses и рекурсивные зависимости. Для каждого шага выполняем soft top-\(K\) выбор переходов через Gumbel-Softmax; полный BPTT не используется.

\[
\pi_{t,k}
=
\operatorname{softmax}_k
\left(
\frac{\log \phi(q_k,h_t,w_t)+g_k}{\tau}
\right),
\qquad
\tilde r_{t+1}
=
\sum_{k=1}^{K}\pi_{t,k}e_{q_k}.
\]

Здесь \(e_{q_k}\in\mathbb R^{d_{\mathrm{role}}}\) — embedding роли автомата, а \(\tau\) — температура Gumbel-Softmax. Это даёт \(O(Kd_{\mathrm{role}})\) на шаг вместо \(O(|Q|d_{\mathrm{role}})\), сохраняет причинность и допускает локальное обучение переходов.

***

## Фронт 2. VSA/SSM-кодирование

**Ключевые работы**

| Работа | Авторы, год | Идея |
|---|---|---|
| *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* | Gu, Dao, 2024 | Селективные SSM с data-dependent затуханием; линейная по длине последовательности рекуррентность.  [arxiv](https://arxiv.org/pdf/2604.21100.pdf) |
| *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (Mamba-2) | Dao, Gu, 2024 | Связывает SSM и linear attention; состояние обновляется как \(S_t=\alpha_tS_{t-1}+v_tk_t^\top\).  [arxiv](https://arxiv.org/html/2412.06464v1) |
| *Gated Delta Networks: Improving Mamba2 with Delta Rule*, arXiv:2412.06464 | Yang et al., 2024 | Добавляет к затухающему состоянию delta-rule: активное стирание прежнего значения перед записью нового.  [arxiv](https://arxiv.org/html/2412.06464v1) |

**Математика Mamba-2 / Gated DeltaNet.** Базовая рекуррентность Mamba-2:

\[
S_t=\alpha_tS_{t-1}+v_tk_t^\top,
\qquad
o_t=S_tq_t,
\qquad
\alpha_t\in(0,1].
\]

Gated DeltaNet уточняет запись:

\[
S_t
=
\alpha_tS_{t-1}
+
\beta_t v_t\left(k_t^\top-\gamma_t k_t^\top S_{t-1}\right),
\]

то есть сначала читает текущее значение по ключу \(k_t\), затем записывает residual \(v_t-\gamma_t(\text{read})\). Это позволяет не только забывать, но и избирательно перезаписывать ассоциации. [arxiv](https://arxiv.org/html/2412.06464v1)

**VSA/HRR-слой.** Пусть \(d_{\mathrm{vsa}}=256\), а роль и филлер представлены векторами:

\[
r_t\in\mathbb R^{d_{\mathrm{vsa}}},
\qquad
f_t\in\mathbb R^{d_{\mathrm{vsa}}}.
\]

Связывание role-filler выполняется circular convolution:

\[
b_t=r_t\circledast f_t,
\qquad
\mathcal F\{b_t\}
=
\mathcal F\{r_t\}\odot\mathcal F\{f_t\},
\]

где \(\circledast\) — cyclic convolution, \(\mathcal F\) — DFT, \(\odot\) — поэлементное произведение. Развязывание:

\[
\hat f_t
=
r_t^{\star}\circledast b_t,
\qquad
r_t^\star=\operatorname{sign}(r_t),
\]

где \(r_t^\star\) — approximate inverse в FHRR/HRR при нормированных фазовых представлениях.

**Выбор для Ziwago v2.0.** Заменяем фиксированные \(W_E,P_l,P\) на **ортогональный VSA-кодер + gated selective SSM**. Ортогональность сохраняет геометрию ролей и предотвращает коллапс similarity; delta-rule даёт интерпретируемое «стирание» прежней роли при смене синтаксической позиции. Сложность — \(O(d_{\mathrm{vsa}}^2)\) на шаг для dense-варианта либо \(O(d_{\mathrm{vsa}}\log d_{\mathrm{vsa}})\) при FFT-based circular convolution.

***

## Фронт 3. Непрерывное списание концептов

**Ключевые работы**

| Работа | Авторы, год | Идея |
|---|---|---|
| *Hopfield Networks is All You Need*, arXiv:2008.02217 | Ramsauer et al., 2020 | Modern Continuous Hopfield Network: непрерывные состояния, экспоненциальная ёмкость, одношаговая retrieval через energy minimization.  [arxiv](https://arxiv.org/abs/2008.02217) |
| *Modern Hopfield Networks meet Encoded Neural Representations*, arXiv:2409.16408 | 2024 | Практическая интеграция modern Hopfield retrieval с encoded neural representations.  [arxiv](https://arxiv.org/html/2409.16408) |
| *Modern Hopfield Networks with Continuous-Time…*, arXiv:2502.10122 | 2025 | Формализует continuous-time энергию и динамику modern Hopfield models.  [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2502.10122) |

**Энергия Modern Hopfield.** Для запроса \(q_t\), паттернов \(X=[x_1,\dots,x_L]\) и обратной температуры \(\beta\):

\[
E(q_t)
=
-\frac{1}{\beta}
\log\sum_{i=1}^{L}
\exp\left(\beta x_i^\top q_t\right)
+
\frac{1}{2}\|q_t\|_2^2.
\]

Update:

\[
q_t^{(n+1)}
=
X^\top
\operatorname{softmax}
\left(
\beta Xq_t^{(n)}
\right).
\]

Это эквивалентно attention retrieval и обеспечивает быстрое притяжение к ближайшему stored pattern. [arxiv](https://arxiv.org/abs/2008.02217)

**Soft semantic depletion.** Вместо бинарного \(a_{j,t}\in\{0,1\}\) вводим непрерывную доступность:

\[
a_{j,t+1}
=
a_{j,t}
\cdot
\exp\left(
-\eta_{\mathrm{dep}}
\cdot
\operatorname{softplus}
\left(
\kappa\left(
\cos(c_{j},\hat c_t)-\rho
\right)
\right)
\right)
+
\eta_{\mathrm{rec}}(1-a_{j,t}).
\]

Здесь \(\eta_{\mathrm{dep}}\) — скорость списания, \(\eta_{\mathrm{rec}}\) — скорость восстановления, \(\rho\) — порог семантической близости. Таким образом, повтор близкого смысла подавляется, но не обнуляется необратимо; это заменяет `empty_fallback` на плавную refractory dynamics.

**Выбор для Ziwago v2.0.** Используем **Modern Hopfield concept bank** с \(L_C=256\) концептами и continuous depletion. Это сохраняет интерпретируемость: каждый концепт имеет явный вектор \(c_j\), а величина \(a_{j,t}\) прямо показывает остаточную доступность.

***

## Фронт 4. Двухбанковая память и графовая маршрутизация

**Ключевые работы**

| Работа | Авторы, год | Идея |
|---|---|---|
| *RetoMaton*, arXiv:2201.12431 | Alon et al., 2022 | Pointer traversal по графу datastore вместо повторного kNN.  [arxiv](https://arxiv.org/html/2201.12431v2) |
| *Local RetoMaton*, arXiv:2508.19271 | 2025 | Symbolic datastore как направленный мультиграф hidden states и предсказанных токенов.  [arxiv](https://arxiv.org/html/2508.19271) |
| *SynCode*, arXiv:2403.01632 | Ugare et al., 2024 | Инкрементальные структуры и кэширование для быстрого пошагового constrained decoding.  [arxiv](https://arxiv.org/html/2403.01632v3) |

**Двухбанковая схема.**

- **Episodic bank \(B_E\):** точные записи \((z_t,w_t,r_t^\*,c_t^\*,b_t)\), без дедупликации.
- **Semantic graph bank \(B_G\):** сжатые кластеры \(q\), рёбра \(q\to q'\), статистика переходов и pointer table.

**Routing.** На каждом шаге выбираем между pointer traversal и global retrieval:

\[
\alpha_t
=
\sigma
\left(
w_\alpha^\top
\begin{bmatrix}
s_{\mathrm{ptr}}\\
s_{\mathrm{glob}}\\
\Delta_{\mathrm{ctx}}
\end{bmatrix}
+b_\alpha
\right),
\]

\[
p_{\mathrm{mem}}(w\mid t)
=
\alpha_t p_{\mathrm{ptr}}(w\mid t)
+
(1-\alpha_t)p_{\mathrm{glob}}(w\mid t).
\]

Pointer traversal используется, если текущий контекст остаётся близок к последнему visited state:

\[
s_{\mathrm{ptr}}
=
\max_{q'\in\mathrm{Out}(q_t)}
\cos(z_t,\bar z_{q'}).
\]

Global retrieval запускается при падении \(s_{\mathrm{ptr}}\) ниже порога \(\theta_{\mathrm{route}}\).

**Consolidation без потери редкости.** Кластеризация выполняется только если:

\[
\operatorname{count}(q)\ge n_{\min},
\qquad
\operatorname{mean}_{i,j\in q}\cos(z_i,z_j)\ge\rho_{\mathrm{merge}},
\qquad
\operatorname{rarity}(q)<\tau_{\mathrm{rare}}.
\]

Редкие конструкции не удаляются: они переводятся в protected episodic bank.

**Выбор для Ziwago v2.0.** Используем **FAISS IVFPQ + pointer graph**. Это сохраняет точность редких эпизодов и уменьшает стоимость глобального поиска; RetoMaton показывает, что pointer traversal может заменить большинство NN-поисков. [arxiv](https://arxiv.org/html/2201.12431v2)

***

## Фронт 5. Мягкое декодирование и валентности

**Ключевые работы**

| Работа | Авторы, год | Идея |
|---|---|---|
| *SynCode*, arXiv:2403.01632 | Ugare et al., 2024 | Инкрементальная grammar mask вместо жёсткой постфактум-коррекции.  [arxiv](https://arxiv.org/html/2403.01632v3) |
| *Outlines* | Willard, Louf, 2023 | DFA/LALR-based grammar-guided generation.  [arxiv](https://arxiv.org/html/2403.01632v3) |
| *Flexible and Efficient Grammar-Constrained Decoding* | 2025 | Сравнивает Outlines, SynCode, XGrammar и GREATGRAMMA; показывает компромиссы preprocessing/online overhead.  [arxiv](http://arxiv.org/pdf/2502.05111.pdf) |

**Soft grammar mask.** Вместо \(-\infty\) вводим интерполяцию логитов:

\[
\ell_t(w)
=
(1-\lambda_{\mathrm{val}})\ell_{\mathrm{base}}(w)
+
\lambda_{\mathrm{val}}\ell_{\mathrm{auto}}(w),
\]

\[
\ell_{\mathrm{auto}}(w)
=
\log p_{\mathrm{auto}}(w\mid h_t,s_t,a_t).
\]

Для запрещённых, но не абсолютно невозможных токенов:

\[
\ell_t(w)
\leftarrow
\ell_t(w)-\mu_{\mathrm{pen}}\left(1-\mathbb 1[w\in\mathcal V_{\mathrm{valid}}]\right),
\qquad
\mu_{\mathrm{pen}}\ge 0.
\]

**Soft-ValidEOS.** Валентность глагола \(v\) задаётся вектором требуемых ролей:

\[
m_v\in\{0,1\}^{R},
\qquad R=|\{\mathrm{SUBJ},\mathrm{PRED},\mathrm{OBJ},\mathrm{IOBJ},\mathrm{MOD},\mathrm{NEG}\}|.
\]

Покрытие:

\[
\operatorname{cov}_t(v)
=
\frac{
\sum_{\rho\in\mathrm{req}(v)}
\mathbb 1[\rho\in\mathrm{filled}_t]
}{
|\mathrm{req}(v)|
}.
\]

Энергия преждевременного EOS:

\[
E_{\mathrm{EOS}}(t)
=
\lambda_{\mathrm{cov}}(1-\operatorname{cov}_t(v))
+
\lambda_{\mathrm{stack}}\|\operatorname{stack}_t\|_1
+
\lambda_{\mathrm{dep}}\max_j(1-a_{j,t}).
\]

EOS разрешён мягко, если:

\[
E_{\mathrm{EOS}}(t)\le\theta_{\mathrm{EOS}}.
\]

Иначе logits для EOS получают штраф:

\[
\ell_t(\mathrm{EOS})
\leftarrow
\ell_t(\mathrm{EOS})
-
\mu_{\mathrm{EOS}}
\max\left(0,E_{\mathrm{EOS}}(t)-\theta_{\mathrm{EOS}}\right).
\]

**Выбор для Ziwago v2.0.** Используем **soft grammar mask + energy-based ValidEOS**. Это устраняет хрупкость `-inf`, сохраняет возможность отката и позволяет обучать валентности из данных, а не только из YAML.

***

## Фронт 6. Локальное обучение

**Ключевые работы**

| Работа | Авторы, год | Идея |
|---|---|---|
| *The Forward-Forward Algorithm*, arXiv:2212.13345 | Hinton, 2022 | Два forward pass: positive и negative; локальная goodness на каждом слое.  [arxiv](https://arxiv.org/html/2212.13345) |
| *e-prop* | Bellec et al., 2020 | Eligibility traces + broadcast learning signal; онлайн-аппроксимация BPTT.  [arxiv](https://arxiv.org/html/2605.15058v1) |
| *Generalizing E-prop to Deep Networks*, arXiv:2512.24506 | 2025 | Расширяет eligibility traces на глубокие рекуррентные сети и DAG.  [ar5iv.labs.arxiv](https://ar5iv.labs.arxiv.org/html/2512.24506) |

**Forward-Forward.** Для слоя \(l\) goodness:

\[
G_l^+
=
\frac{1}{d_l}\sum_i h_{l,i}^{+2},
\qquad
G_l^-
=
\frac{1}{d_l}\sum_i h_{l,i}^{-2}.
\]

Локальная loss:

\[
\mathcal L_{\mathrm{FF},l}
=
-\log
\left(
\sigma(G_l^+-\theta_l)
\right)
-
\log
\left(
1-\sigma(G_l^- -\theta_l)
\right).
\]

Positive pass увеличивает goodness на корректных данных, negative pass уменьшает на негативных. [arxiv](https://arxiv.org/html/2212.13345)

**e-prop.** Для параметра \(\theta\) рекуррентного слоя:

\[
\epsilon_t^\theta
=
\frac{\partial h_t}{\partial\theta}
+
\frac{\partial h_t}{\partial h_{t-1}}\epsilon_{t-1}^\theta,
\]

\[
\Delta\theta_t
=
-\eta_{\mathrm{ep}}
\cdot
\epsilon_t^\theta
\cdot
L_t,
\]

где \(L_t\) — online learning signal, например ошибка предсказания следующей роли или EOS. Это позволяет обучать рекуррентные переходы без хранения полной unfolded history. [arxiv](https://arxiv.org/html/2605.15058v1)

**Выбор для Ziwago v2.0.** Используем **e-prop для VSA/SSM и стека** + **local CE/FF для автомата**. Это сохраняет принцип `v1.0` — no BPTT — но даёт корректный temporal credit assignment.

***

# ЧАСТЬ II. Спецификация Ziwago v2.0 (Frontier)

## 1. Индексация и причинность

Последовательность:

\[
w_1,\dots,w_T.
\]

На шаге \(t\) модель видит только:

\[
\mathcal H_t=\{w_1,\dots,w_t\}.
\]

Предсказание:

\[
\hat w_{t+1}=f_\theta(\mathcal H_t).
\]

Запрещено:

- использование \(w_{t+1}\) при формировании \(h_t,z_t,r_t,a_t\);
- post-hoc repair;
- lookahead за пределами уже сгенерированного префикса;
- обновление памяти будущими токенами.

Все состояния обновляются строго как:

\[
X_{t+1}=F(X_t,w_t),
\]

где \(X_t\) включает \(h_t,l_t,z_t,r_t,\mathrm{stack}_t,a_t,M_t^E,M_t^G\).

***

## 2. Размерности и гиперпараметры

| Параметр | Значение |
|---|---|
| \(d_{\mathrm{model}}\) | 256 |
| \(d_{\mathrm{vsa}}\) | 256 |
| \(d_{\mathrm{role}}\) | 64 |
| \(d_{\mathrm{stack}}\) | 64 |
| \(d_z\) | 128 |
| \(d_h\) | 256 |
| \(d_c\) | 256 |
| \(L_C\) | 256 |
| \(R\) | 6 |
| \(K_{\mathrm{mem}}\) | 32 |
| \(K_{\mathrm{auto}}\) | 8 |
| \(N_{\mathrm{mem}}\) | настраиваемый, default 100k |
| \(n_{\mathrm{stack}}\) | 16 |
| \(\tau_{\mathrm{gumbel}}\) | 1.0 |
| \(\eta_{\mathrm{dep}}\) | 0.15 |
| \(\eta_{\mathrm{rec}}\) | 0.02 |
| \(\rho\) | 0.72 |
| \(\theta_{\mathrm{route}}\) | 0.55 |
| \(\theta_{\mathrm{EOS}}\) | 0.20 |
| \(\lambda_{\mathrm{val}}\) | 0.65 |
| \(\mu_{\mathrm{pen}}\) | 6.0 |
| \(\mu_{\mathrm{EOS}}\) | 8.0 |
| \(\eta_{\mathrm{ep}}\) | 1e-3 |
| seed | 42 |

***

## 3. VSA/SSM-кодировщик

### Surface embedding

Для токена \(w_t\):

\[
e_t^w=E_{\mathrm{tok}}[w_t]\in\mathbb R^{64},
\qquad
e_t^r=E_{\mathrm{role}}[r_t]\in\mathbb R^{64},
\qquad
e_t^c=E_{\mathrm{concept}}[c_t]\in\mathbb R^{64}.
\]

Конкатенация:

\[
\tilde e_t=
[e_t^w;e_t^r;e_t^c]\in\mathbb R^{192}.
\]

Проекция:

\[
x_t=
\operatorname{LayerNorm}
\left(
W_E\tilde e_t
\right),
\qquad
W_E\in\mathbb R^{256\times192}.
\]

\(W_E\) инициализируется ортогонально:

\[
W_E=QR,
\qquad
Q^\top Q=I.
\]

### VSA binding

Роль и филлер:

\[
r_t=\phi_R(\tilde e_t)\in\mathbb R^{256},
\qquad
f_t=\phi_F(\tilde e_t)\in\mathbb R^{256}.
\]

Нормировка:

\[
r_t\leftarrow\frac{r_t}{\|r_t\|_2},
\qquad
f_t\leftarrow\frac{f_t}{\|f_t\|_2}.
\]

Binding:

\[
b_t=r_t\circledast f_t.
\]

Superposition в контексте:

\[
B_t=\sum_{\tau=1}^{t}\gamma^{t-\tau}b_\tau,
\qquad
\gamma=0.92.
\]

### Selective SSM

Пусть:

\[
k_t=W_Kx_t\in\mathbb R^{64},
\qquad
v_t=W_Vx_t\in\mathbb R^{256},
\qquad
q_t=W_Qx_t\in\mathbb R^{64}.
\]

Data-dependent gate:

\[
\alpha_t=
\sigma
\left(
w_\alpha^\top x_t+b_\alpha
\right).
\]

State:

\[
S_t=
\alpha_tS_{t-1}
+
\beta_t v_tk_t^\top,
\qquad
S_t\in\mathbb R^{256\times64}.
\]

Readout:

\[
o_t=S_tq_t\in\mathbb R^{256}.
\]

Delta correction:

\[
S_t
=
\alpha_tS_{t-1}
+
\beta_t v_t
\left(
k_t^\top-\gamma_tk_t^\topS_{t-1}
\right).
\]

### Контекстный вектор

\[
h_t=
\operatorname{LayerNorm}
\left(
0.8\operatorname{Roll}(h_{t-1},1)
+
0.2x_t
+
0.35o_t
+
0.25B_t
\right).
\]

### Event key

\[
z_t=
\operatorname{LayerNorm}
\left(
W_z[h_t;\operatorname{Roll}(h_t,1);b_t;o_t]
\right),
\qquad
z_t\in\mathbb R^{128}.
\]

***

## 4. Дифференцируемый стековый автомат

### Состояния

Роли:

\[
\mathcal R=
\{\mathrm{START},\mathrm{SUBJ},\mathrm{PRED},\mathrm{OBJ},\mathrm{IOBJ},\mathrm{MOD},\mathrm{NEG},\mathrm{BOUNDARY},\mathrm{EOS}\}.
\]

Стек хранит до \(n_{\mathrm{stack}}=16\) вложенных контекстов:

\[
\mathrm{stack}_t=
[s_{t,1},\dots,s_{t,n_{\mathrm{stack}}],
\qquad
s_{t,i}\in\mathbb R^{64}.
\]

### Push / pop

Push probability:

\[
p_t^{\mathrm{push}}
=
\sigma
\left(
w_p^\top[h_t;z_t;r_t]+b_p
\right).
\]

Pop probability:

\[
p_t^{\mathrm{pop}}
=
\sigma
\left(
w_q^\top[h_t;z_t;r_t]+b_q
\right).
\]

Soft push:

\[
\mathrm{stack}_{t+1}
=
\operatorname{concat}
\left(
\operatorname{shift}(\mathrm{stack}_t,1),
\tilde s_t
\right),
\]

\[
\tilde s_t=
p_t^{\mathrm{push}}
\cdot
\tanh
\left(
W_s[h_t;z_t]
\right).
\]

Soft pop:

\[
\mathrm{stack}_{t+1}
=
(1-p_t^{\mathrm{pop}})\mathrm{stack}_t
+
p_t^{\mathrm{pop}}
\operatorname{shift}(\mathrm{stack}_t,-1).
\]

### Transition distribution

Для каждого кандидата роли \(r\in\mathcal R\):

\[
\psi_t(r)
=
w_r^\top[h_t;z_t;\mathrm{stack}_t;a_t]+b_r.
\]

Gumbel-Softmax:

\[
\pi_t(r)
=
\operatorname{softmax}_r
\left(
\frac{\psi_t(r)+g_r}{\tau_{\mathrm{gumbel}}}
\right).
\]

Ожидаемая следующая роль:

\[
\tilde r_{t+1}
=
\sum_{r\in\mathcal R}\pi_t(r)e_r.
\]

### Local learning

Local CE для oracle role \(r_{t+1}^\*\):

\[
\mathcal L_{\mathrm{role}}
=
-\log\pi_t(r_{t+1}^\*).
\]

e-prop update:

\[
\epsilon_t^{W_r}
=
\frac{\partial\tilde r_{t+1}}{\partial W_r}
+
\frac{\partial\tilde r_{t+1}}{\partial \mathrm{stack}_t}
\epsilon_{t-1}^{\mathrm{stack}},
\]

\[
\Delta W_r
=
-\eta_{\mathrm{ep}}
\epsilon_t^{W_r}
L_t^{\mathrm{role}}.
\]

***

## 5. Непрерывное списание концептов

Concept bank:

\[
C=
[c_1,\dots,c_{256}],
\qquad
c_j\in\mathbb R^{256}.
\]

Query:

\[
\hat c_t=
\operatorname{LayerNorm}
\left(
W_c[h_t;z_t]
\right).
\]

Modern Hopfield retrieval:

\[
p_t^c
=
\operatorname{softmax}
\left(
\beta_C C\hat c_t
\right),
\qquad
\beta_C=12.
\]

Selected concept:

\[
\tilde c_t=
\sum_{j=1}^{256}p_t^c(j)c_j.
\]

Depletion:

\[
a_{j,t+1}
=
a_{j,t}
\exp
\left(
-\eta_{\mathrm{dep}}
\operatorname{softplus}
\left(
\kappa(\cos(c_j,\tilde c_t)-\rho)
\right)
\right)
+
\eta_{\mathrm{rec}}(1-a_{j,t}).
\]

Initial:

\[
a_{j,0}=1.
\]

Clamp:

\[
a_{j,t}\in[\epsilon_a,1],
\qquad
\epsilon_a=0.05.
\]

***

## 6. Soft-ValidEOS

Valency vector:

\[
m_v\in\{0,1\}^{6}.
\]

Filled roles:

\[
\mathrm{filled}_t=
\{\rho\in\mathcal R:\pi_t(\rho)\ge0.5\}.
\]

Coverage:

\[
\operatorname{cov}_t(v)
=
\frac{
\sum_{\rho\in\mathrm{req}(v)}
\mathbb 1[\rho\in\mathrm{filled}_t]
}{
|\mathrm{req}(v)|
}.
\]

Energy:

\[
E_{\mathrm{EOS}}(t)
=
\lambda_{\mathrm{cov}}(1-\operatorname{cov}_t(v))
+
\lambda_{\mathrm{stack}}\|\mathrm{stack}_t\|_1
+
\lambda_{\mathrm{dep}}
\max_j(1-a_{j,t}).
\]

Logit interpolation:

\[
\ell_t(w)
=
(1-\lambda_{\mathrm{val}})\ell_{\mathrm{base}}(w)
+
\lambda_{\mathrm{val}}\ell_{\mathrm{auto}}(w).
\]

EOS penalty:

\[
\ell_t(\mathrm{EOS})
\leftarrow
\ell_t(\mathrm{EOS})
-
\mu_{\mathrm{EOS}}
\max
\left(
0,
E_{\mathrm{EOS}}(t)-\theta_{\mathrm{EOS}}
\right).
\]

Это заменяет жёсткое `-inf` на непрерывный energy barrier.

***

## 7. Двухбанковая память

### Episodic bank

\[
B_E=
\{(z_i,w_i,r_i^\*,c_i^\*,b_i)\}_{i=1}^{N_{\mathrm{mem}}}.
\]

Без дедупликации. Retrieval:

\[
s_i=
\cos(z_t,z_i),
\]

\[
p_{\mathrm{glob}}(w)
=
\sum_{i\in\operatorname{TopK}(s_i,K_{\mathrm{mem}})}
\frac{\exp(\gamma s_i)}
{\sum_{j\in\operatorname{TopK}}\exp(\gamma s_j)}
\mathbb 1[w_i=w].
\]

### Graph bank

States:

\[
q\in Q,
\qquad
\bar z_q=\frac{1}{|q|}\sum_{i\in q}z_i.
\]

Edges:

\[
q\to q'
\quad\text{если}\quad
\exists i\in q,j\in q':
z_j=\operatorname{next}(z_i).
\]

Pointer traversal:

\[
p_{\mathrm{ptr}}(w)
=
\operatorname{softmax}
\left(
\gamma_{\mathrm{ptr}}
\cos(z_t,\bar z_{q'})
\right).
\]

Routing:

\[
\alpha_t=
\sigma
\left(
w_\alpha^\top
[s_{\mathrm{ptr}};s_{\mathrm{glob}};\Delta_{\mathrm{ctx}}]
+b_\alpha
\right).
\]

Final memory distribution:

\[
p_{\mathrm{mem}}(w)
=
\alpha_tp_{\mathrm{ptr}}(w)
+
(1-\alpha_t)p_{\mathrm{glob}}(w).
\]

### Consolidation

Кластеризация разрешена только если:

\[
\operatorname{count}(q)\ge n_{\min},
\qquad
\operatorname{mean}\cos(z_i,z_j)\ge\rho_{\mathrm{merge}},
\qquad
\operatorname{rarity}(q)<\tau_{\mathrm{rare}}.
\]

Редкие конструкции остаются в \(B_E\).

***

## 8. Обучение

### Losses

\[
\mathcal L
=
\mathcal L_{\mathrm{LM}}
+
\lambda_1\mathcal L_{\mathrm{role}}
+
\lambda_2\mathcal L_{\mathrm{EOS}}
+
\lambda_3\mathcal L_{\mathrm{mem}}
+
\lambda_4\mathcal L_{\mathrm{FF}}.
\]

- \(\mathcal L_{\mathrm{LM}}\): cross-entropy следующего токена.
- \(\mathcal L_{\mathrm{role}}\): local CE для роли автомата.
- \(\mathcal L_{\mathrm{EOS}}\): binary CE для корректности EOS.
- \(\mathcal L_{\mathrm{mem}}\): contrastive loss для retrieval.
- \(\mathcal L_{\mathrm{FF}}\): local Forward-Forward goodness loss.

### Forward-Forward

\[
G_l^+
=
\frac{1}{d_l}\sum_i h_{l,i}^{+2},
\qquad
G_l^-
=
\frac{1}{d_l}\sum_i h_{l,i}^{-2},
\]

\[
\mathcal L_{\mathrm{FF},l}
=
-\log\sigma(G_l^+-\theta_l)
-
\log(1-\sigma(G_l^- -\theta_l)).
\]

***

## 9. Обязательные эксперименты

| Эксперимент | v1.0 | v2.0 | Метрики |
|---|---|---|---|
| Flat SV/SVO | baseline | улучшение | role accuracy, EOS F1 |
| Ditransitive SVIOBJ | слабо | обязательно | IOBJ accuracy |
| Relative clause | не поддерживается | stack depth 1–3 | nesting accuracy |
| Negation | частично | обязательно | NEG accuracy |
| Boundary reset | baseline | улучшение | reset accuracy |
| Noise \(p\in\{0,0.05,0.10,0.20,0.30\}\) | baseline | robustness | degradation curve |
| Memory scale | flat kNN | two-bank | latency, recall@K |
| Retrieval ablation | full | no pointer / no graph / no episodic | perplexity, accuracy |
| Automaton ablation | manual FSM | W-PDA / no stack / no Gumbel | role accuracy |
| Valency ablation | hard `-inf` | soft energy | invalid EOS rate |
| Local learning ablation | 1-step MLP | e-prop / FF / no local | convergence, accuracy |

### Baselines

- kNN-LM.
- RetoMaton.
- Чистый retrieval без автомата.
- Поверхностный Markov.
- Random frozen key.
- v1.0 manual FSM.
- v1.0 trained 1-step MLP.

***

## 10. Критерии успеха

v2.0 считается успешным, если:

- role accuracy на nested clauses выше v1.0 минимум на 10 pp;
- ditransitive IOBJ accuracy выше 90%;
- invalid EOS rate ниже 2%;
- latency не хуже 2x относительно v1.0;
- memory retrieval сохраняет recall@32 не ниже 95%;
- при noise 0.30 деградация не более 15 pp;
- отсутствие post-hoc repair подтверждается audit log.