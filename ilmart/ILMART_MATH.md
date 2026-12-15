# ILMART: fit, predict e predict_explain in formule

Riferimenti: `src/ilmart/ilmart.py` (fit) e `src/ilmart/ilmart_distill.py` (predict, predict_explain).

Notazione: $x \in \mathbb{R}^d$ è il vettore delle feature di un documento, $q$ una query, $y$ le etichette di rilevanza.

---

## 1. `fit`: LambdaMART vincolato in due fasi

LambdaMART costruisce un ensemble di alberi di regressione

$$
F(x) = \sum_{t=1}^{T} \eta\, f_t(x)
$$

dove ogni albero $f_t$ approssima i *lambda-gradienti* del ranking: per ogni coppia $(i,j)$ della stessa query con $y_i > y_j$

$$
\lambda_{ij} = \frac{-\sigma\,|\Delta \mathrm{NDCG}_{ij}|}{1 + e^{\sigma (s_i - s_j)}}, \qquad
\lambda_i = \sum_{j:\,y_i>y_j} \lambda_{ij} - \sum_{j:\,y_j>y_i} \lambda_{ji}
$$

con $s_i = F(x_i)$. ILMART non cambia la loss: cambia **quali feature può usare ogni albero**. Sia $\phi(f_t) \subseteq \{1..d\}$ l'insieme delle feature su cui l'albero $f_t$ fa split.

### Fase 1: effetti principali (`fit_main_effects`)

Vincolo: $|\phi(f_t)| \le 1$ per ogni albero, e al più `n_main_effects` feature distinte in tutto. Raggruppando gli alberi per feature:

$$
F_1(x) = c + \sum_{j \in M} g_j(x_j), \qquad |M| \le \texttt{n\_main\_effects}
$$

Ogni $g_j$ è una funzione a gradini di una sola variabile (un GAM).

Come si sceglie $M$ (`main_strategy`):

| strategia | come si sceglie $M$ |
|---|---|
| `greedy` | lo decide LightGBM durante il boosting (`max_tree_interactions=1`, `max_interactions=n_main_effects`): le prime feature scelte occupano i posti disponibili |
| `prev` | le prime `n_main_effects` feature di `feat_imp`, fornito dall'utente |
| `contrib` | si allena prima un modello preliminare (alberi a 3 foglie, lr 0.1, `contrib_boosting_rounds` round), si calcola per ogni feature $\overline{|H_j|}$ (media del valore assoluto della sua tabella, vedi §2) e si tengono le prime `n_main_effects` |

### Fase 2: interazioni a coppie (`fit_inter_effects`)

Sia $M' \subseteq M$ l'insieme delle feature con gain $> 0$ in $F_1$. Il boosting **riparte da $F_1$** (`init_model`) con il vincolo che ogni albero usi le feature di una coppia ammessa $\{j,k\} \in P$, con $j,k \in M'$ e $|P| \le$ `num_interactions`:

$$
F(x) = c + \sum_{j \in M} g_j(x_j) + \sum_{\{j,k\} \in P} g_{jk}(x_j, x_k)
$$

(Un albero della fase 2 che usa una sola feature di una coppia aggiorna di fatto il $g_j$ corrispondente.) Il vincolo $j,k \in M'$ è il *principio gerarchico*: una coppia è ammessa solo se entrambe le feature sono già effetti principali.

| strategia | come si sceglie $P$ |
|---|---|
| `greedy` | tutte le coppie di $M'$ ammesse, LightGBM ne usa al più `num_interactions` |
| `prev` | coppie delle prime $n$ feature di `feat_imp` $\cap\, M'$, con $n$ minimo tale che $\binom{n}{2} >$ `num_interactions` |
| `contrib` | modello preliminare con tutte le coppie, poi le `num_interactions` coppie con $\overline{|H_{jk}|}$ maggiore |

Entrambe le fasi usano early stopping sul validation set; `num_boosting_rounds` è il massimo **per fase**.

---

## 2. Distillazione in tabelle (`IlmartDistill`)

Il modello $F$ è additivo su insiemi di al più 2 feature, quindi si può riscrivere esattamente come somma di tabelle.

**Bin.** Per ogni feature $j$ si raccolgono tutte le soglie usate negli split di qualunque albero, ordinate:
$v_{j,0} = -\infty < v_{j,1} < \dots < v_{j,m_j} < v_{j,m_j+1} = +\infty$.
Il bin di un valore è

$$
b_j(x_j) = i \iff x_j \in (v_{j,i},\, v_{j,i+1}]
$$

(`np.searchsorted(..., side="left")`). Poiché lo split LightGBM è $x_j \le \text{soglia}$, ogni foglia corrisponde a un *box* di bin.

**Tabelle.** Per ogni insieme di feature $S$ usato da qualche albero (sorted tuple, $|S| \in \{0,1,2\}$):

$$
H_S[\mathbf{b}] = \sum_{t:\,\phi(f_t)=S}\ \sum_{\ell \in \text{foglie}(f_t)} w_\ell \cdot \mathbb{1}\big[\mathbf{b} \in \text{box}(\ell)\big]
$$

dove $w_\ell$ è `leaf_value` (che in LightGBM include già il learning rate). $H_\emptyset$ contiene la costante degli alberi senza split.

---

## 3. `predict`

Somma di lookup, una per tabella:

$$
\hat F(x) = \sum_{S} H_S\big[b_S(x)\big], \qquad b_S(x) = (b_j(x_j))_{j \in S}
$$

Costo: $O(\#\text{tabelle} \cdot \log m)$ per documento, indipendente dal numero di alberi. Per costruzione $\hat F(x) = $ `booster.predict(x)` (raw score). Valori NaN e split categorici non sono supportati (`ValueError`).

---

## 3b. `predict_contrib`: contributi per tabella

Restituisce un termine per ogni tabella (chiavi `(j,)` e `(j,k)`), più la baseline in `()`, e la somma dà sempre $\hat F(x)$.

- **Senza background**: valori grezzi $H_S[b_S(x)]$, baseline $= H_\emptyset$. Attenzione: ogni $H_S$ è definita a meno di una costante (spostare $+c$ da $H_1$ a $H_2$ non cambia il modello), quindi il valore assoluto di un contributo grezzo non ha significato.
- **Con background**: tabelle centrate

$$
\tilde H_S(x) = H_S[b_S(x)] - \mathbb{E}_{z\sim B}\,H_S[b_S(z)], \qquad \text{baseline} = \mathbb{E}_{z\sim B}\,\hat F(z)
$$

  Per un effetto principale $\tilde H_j(x) = \varphi_j(x)$ (lo SHAP di §4); una coppia resta un termine unico invece di essere divisa tra $j$ e $k$.

---

## 4. `predict_explain`: SHAP interventional esatto

Dato un *background* $B = \{z^{(1)},\dots,z^{(N)}\}$ (es. il training set), si vuole $\varphi_j(x)$ tale che

$$
\sum_j \varphi_j(x) = \hat F(x) - \frac{1}{N}\sum_{n} \hat F(z^{(n)})
$$

**Decomposizione per tabella.** I valori di Shapley sono lineari nel gioco, e $H_S$ dipende solo dalle feature in $S$ (le altre sono *dummy* per quel termine). Quindi

$$
\varphi_j(x) = \sum_{S \ni j} \varphi_j^{(S)}(x)
$$

e ogni $\varphi_j^{(S)}$ si calcola su un gioco con sole $k=|S| \le 2$ feature ($2^k \le 4$ coalizioni).

**Valore di una coalizione** $A \subseteq S$ (le feature in $A$ fissate al valore di $x$, le altre $S\setminus A$ prese dal background, congiuntamente):

$$
v_S(A;x) = \frac{1}{N}\sum_{n=1}^{N} H_S\big[\,b_A(x),\ b_{S\setminus A}(z^{(n)})\,\big]
$$

Nel codice è un prodotto scalare tra la tabella (con gli assi fissati indicizzati da $x$) e la distribuzione empirica congiunta `probs` dei bin delle feature libere nel background.

**Formula di Shapley:**

$$
\varphi_j^{(S)}(x) = \sum_{A \subseteq S\setminus\{j\}} \frac{|A|!\,(k-|A|-1)!}{k!}\Big[v_S(A\cup\{j\};x) - v_S(A;x)\Big]
$$

Casi espliciti:

- **Effetto principale** ($S=\{j\}$):
  $\varphi_j^{(S)}(x) = H_j[b_j(x_j)] - \mathbb{E}_{z\sim B}\, H_j[b_j(z_j)]$
- **Coppia** ($S=\{j,k\}$), con $v_\emptyset = \mathbb{E}_z H(z_j,z_k)$, $v_j = \mathbb{E}_z H(x_j,z_k)$, $v_k = \mathbb{E}_z H(z_j,x_k)$, $v_{jk} = H(x_j,x_k)$:

$$
\varphi_j^{(S)} = \tfrac12\big[(v_j - v_\emptyset) + (v_{jk} - v_k)\big], \qquad
\varphi_k^{(S)} = \tfrac12\big[(v_k - v_\emptyset) + (v_{jk} - v_j)\big]
$$

  e $\varphi_j^{(S)} + \varphi_k^{(S)} = v_{jk} - v_\emptyset$.

**Efficienza.** Sommando su $j$ e $S$: $\sum_j \varphi_j(x) = \sum_{S\neq\emptyset}\big(H_S[b_S(x)] - \mathbb{E}_z H_S[b_S(z)]\big) = \hat F(x) - \mathbb{E}_z \hat F(z)$ (la costante $H_\emptyset$ si cancella). I valori coincidono con `shap.TreeExplainer(booster, data=background, feature_perturbation="interventional")`, ma il costo è $O(\#\text{tabelle}\cdot 4 \cdot (n + N))$ invece di dipendere da alberi × background.

Le feature non usate da nessun albero ricevono $\varphi_j = 0$.
