import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv('/home/15634287685/Área de trabalho/python/trimestre 2/aula 3/Salary_dataset.csv')
df = df.dropna(subset=['YearsExperience', 'Salary'])

treino, teste = train_test_split(df, test_size=0.2, random_state=42)

X_treino = treino[['YearsExperience']]
y_treino = treino['Salary']

modelo = LinearRegression()
modelo.fit(X_treino, y_treino)

X_teste = teste[['YearsExperience']]
previsoes = modelo.predict(X_teste)

resultado = teste.copy()
resultado['previsao_do_modelo'] = previsoes
resultado['previsao_do_modelo'] = resultado['previsao_do_modelo'].round(2)

print("=== COMO O MODELO SE SAIU? ===")
print("Anos de Experiência (X) | Salário Real (y) | O que o Modelo Previu")
print("-" * 70)
tabela_final = resultado[['YearsExperience', 'Salary', 'previsao_do_modelo']]
print(tabela_final.head(5).to_string(index=False))

plt.figure(figsize=(9, 5))

plt.scatter(X_treino, y_treino, color='steelblue', alpha=0.8, label='Dados de Treino', marker='x', s=60)
plt.scatter(X_teste, teste['Salary'], color='orange', alpha=0.8, label='Dados de Teste', marker='o', s=50)

df_reta = pd.DataFrame({'YearsExperience': np.linspace(df['YearsExperience'].min(), df['YearsExperience'].max(), 100)})
y_reta = modelo.predict(df_reta)
plt.plot(df_reta['YearsExperience'], y_reta, color='green', linewidth=2.5, label='Melhor ajuste (Reta)')

plt.xlabel('Anos de Experiência', fontsize=12)
plt.ylabel('Salário', fontsize=12)
plt.title('Anos de Experiência vs Salário', fontsize=13)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig('grafico_salario.png', dpi=150)
plt.show()