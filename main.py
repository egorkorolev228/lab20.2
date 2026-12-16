import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

# ── Шаг 1. Подготовка данных ──────────────────────────────────────────
df = pd.read_csv('robots.csv')
X = df[['battery', 'temperature', 'errors']]
y = df['service']

print(df.head())
print('Классы:', y.value_counts().to_dict())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)
print('Размеры:', len(X_train), len(X_test))

# ── Шаг 2. Дерево и картинка ─────────────────────────────────────────
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

plt.figure(figsize=(14, 7))
plot_tree(model, feature_names=list(X.columns),
          class_names=['normal', 'service'], filled=True, fontsize=9)
plt.tight_layout()
plt.savefig('tree.png', dpi=140)
plt.close()

# ── Шаг 3. Проверка модели ───────────────────────────────────────────
print('Accuracy:', round(accuracy_score(y_test, pred), 3))
cm = confusion_matrix(y_test, pred, labels=[0, 1])
print('Матрица ошибок:\n', cm)

new_robot = pd.DataFrame([[20, 50, 1]], columns=X.columns)
print('Новый робот [20,50,1]:', model.predict(new_robot)[0])

# ── Задание 1. Эксперимент с глубиной ────────────────────────────────
X_sub, X_val, y_sub, y_val = train_test_split(
    X_train, y_train, test_size=0.25, stratify=y_train, random_state=42)

print('\nЗадание 1 — глубина / train / validation')
for depth in (1, 3, 6):
    m = DecisionTreeClassifier(max_depth=depth, random_state=42)
    m.fit(X_sub, y_sub)
    print(f'  depth={depth}: train={round(m.score(X_sub, y_sub), 3)} '
          f'val={round(m.score(X_val, y_val), 3)}')

# ── Задание 2. Первое неверное предсказание ──────────────────────────
print('\nЗадание 2 — первая ошибка')
found = False
for i, (true_lbl, pred_lbl) in enumerate(zip(y_test.to_numpy(), pred)):
    if true_lbl != pred_lbl:
        print('  Позиция в тесте:', i)
        print('  Признаки:', X_test.iloc[i].to_dict())
        print('  Правильный класс:', true_lbl, '| прогноз:', pred_lbl)
        found = True
        break
if not found:
    print('  Ошибок нет.')

# ── Задание 3. Два новых робота и правило генератора ─────────────────
print('\nЗадание 3 — новые роботы')
rule = lambda b, t, e: int(b < 30 or (t > 72 and e >= 3) or e >= 7)
for vec in ([90, 40, 0], [15, 85, 8]):
    row = pd.DataFrame([vec], columns=X.columns)
    p = int(model.predict(row)[0])
    r = rule(*vec)
    print(f'  {vec} → прогноз={p}, правило={r} '
          f'({"совпало" if p == r else "расхождение — 6% меток случайны"})')