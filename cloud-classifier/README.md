# Cloud Classifier

Este projeto contém ferramentas para classificação de tipos de nuvens.

## Como abrir e rodar o EDA (Análise Exploratória de Dados)

O arquivo `eda_nuvens.py` é um notebook criado utilizando o framework **Marimo**. Para visualizá-lo e interagir com ele, siga os passos abaixo:

### 1. Pré-requisitos

Certifique-se de ter o Python 3.13 ou superior instalado. Recomenda-se criar um ambiente virtual (venv) para instalar as dependências.

```powershell
# Crie um ambiente virtual (opcional, mas recomendado)
python -m venv .venv
# Ative o ambiente virtual
.\.venv\Scripts\activate
```

### 2. Instalar dependências

Como o projeto possui um arquivo `pyproject.toml`, você pode baixar e instalar as bibliotecas necessárias rodando:

```powershell
pip install .
```

### 3. Abrir o notebook

Com o `marimo` instalado, rode o seguinte comando no terminal (na raiz do projeto `cloud-classifier`):

```powershell
marimo edit notebooks/eda_nuvens.py
```

Isso irá iniciar um servidor local e abrir automaticamente o notebook no seu navegador padrão. Você poderá rodar as células, visualizar os dados interativamente ou realizar alterações no código (que serão salvas de volta no arquivo).