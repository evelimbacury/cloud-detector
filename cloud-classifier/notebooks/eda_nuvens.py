import marimo

__generated_with = "0.19.11"
app = marimo.App(width="medium")


@app.cell
def _():
    from torchvision import datasets, transforms

    transformacao_treino = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor()
    ])

    transformacao_teste = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])


    dados_treino = datasets.ImageFolder(root='/Users/eveli/OneDrive/Desktop/Pessoal/CloudTypeDetector/cloud-classifier/data/train', transform=transformacao_treino)
    dados_teste = datasets.ImageFolder(root='/Users/eveli/OneDrive/Desktop/Pessoal/CloudTypeDetector/cloud-classifier/data/test', transform=transformacao_teste)

    print("Classes encontradas: ", dados_treino.classes)
    return dados_teste, dados_treino


@app.cell
def _(dados_teste, dados_treino):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import models
    import torch.nn as nn

    tamanho_do_lote = 32

    carregador_treino = DataLoader(dados_treino, batch_size=tamanho_do_lote, shuffle=True)
    carregador_teste = DataLoader(dados_teste, batch_size=tamanho_do_lote, shuffle=True)

    print(f"Total de lotes de treino gerados: {len(carregador_treino)}")

    modelo_base = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    for parametro in modelo_base.parameters():
        parametro.requires_grad_(False)

    numero_de_classes = len(dados_treino.classes)

    numero_de_features_entrada = modelo_base.classifier[3].in_features

    modelo_base.classifier[3] = nn.Linear(numero_de_features_entrada, numero_de_classes)

    print(f"Modelo configurado com sucesso para reconhecer {numero_de_classes} tipos de nuvens!")
    return carregador_teste, carregador_treino, modelo_base, nn, torch


@app.cell
def _(carregador_treino, modelo_base, nn, torch):
    import torch.optim as optim

    criterio = nn.CrossEntropyLoss() 

    otimizador = optim.Adam(modelo_base.classifier[3].parameters(), lr=0.001)

    if torch.cuda.is_available():
        dispositivo = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dispositivo = torch.device("mps")
    else:
        dispositivo = torch.device("cpu")

    modelo_finetune = modelo_base.to(dispositivo)
    print(f"Iniciando o treinamento usando: {dispositivo}")

    numero_de_epocas = 25

    for epoca in range(numero_de_epocas):
        modelo_finetune.train() 
        erro_total = 0.0
        acertos = 0
        total = 0

        for imagens, rotulos in carregador_treino:
            imagens, rotulos = imagens.to(dispositivo), rotulos.to(dispositivo)

            otimizador.zero_grad()

            previsoes = modelo_finetune(imagens)

            erro = criterio(previsoes, rotulos)

            erro.backward()

            otimizador.step()

            erro_total += erro.item()
            _, palpites_finais = torch.max(previsoes.data, 1)
            total += rotulos.size(0)
            acertos += (palpites_finais == rotulos).sum().item()

        precisao = 100 * acertos / total
        erro_medio = erro_total / len(carregador_treino)
        print(f"Época {epoca+1}/{numero_de_epocas} | Erro Médio: {erro_medio:.4f} | Precisão no Treino: {precisao:.2f}%")

    print("Treinamento concluído com sucesso!")
    return criterio, dispositivo, modelo_finetune, optim


@app.cell
def _(carregador_teste, dispositivo, modelo_finetune, torch):
    modelo_finetune.eval() 

    acertos_teste = 0
    total_teste = 0

    print("Iniciando a avaliação com os dados de teste...")

    with torch.no_grad(): 
        for imgs_teste, labels_teste in carregador_teste:
            imgs_teste = imgs_teste.to(dispositivo)
            labels_teste = labels_teste.to(dispositivo)
        
            saidas_teste = modelo_finetune(imgs_teste)
        
            _, preds_teste = torch.max(saidas_teste, 1)
        
            total_teste += labels_teste.size(0)
            acertos_teste += (preds_teste == labels_teste).sum().item()

    precisao_teste = 100 * acertos_teste / total_teste
    print(f"🎯 Precisão Final no Teste (Dados Inéditos): {precisao_teste:.2f}%")
    return


@app.cell
def _(
    carregador_treino,
    criterio,
    dispositivo,
    modelo_base,
    modelo_finetune,
    optim,
):
    # 1. Descongelando os últimos 4 blocos da extração de características
    for param_ft in modelo_base.features[-4:].parameters():
        param_ft.requires_grad_(True)

    print("Camadas profundas descongeladas para aprender texturas de nuvens!")

    # 2. Novo Otimizador
    otimizador_finetune_profundo = optim.Adam(
        filter(lambda p: p.requires_grad, modelo_base.parameters()), 
        lr=0.0001
    )

    # 3. Rodando um novo mini-treinamento
    total_epocas_finetune = 10

    print(f"Iniciando o Fine-Tuning profundo no dispositivo: {dispositivo}...")

    for indice_epoca in range(total_epocas_finetune):
        modelo_finetune.train()
        acumulador_perda_ft = 0.0
    
        for batch_imgs_ft, batch_labels_ft in carregador_treino:
            batch_imgs_ft = batch_imgs_ft.to(dispositivo)
            batch_labels_ft = batch_labels_ft.to(dispositivo)
        
            otimizador_finetune_profundo.zero_grad()
        
            saidas_ft = modelo_finetune(batch_imgs_ft)
            perda_ft = criterio(saidas_ft, batch_labels_ft)
        
            perda_ft.backward()
            otimizador_finetune_profundo.step()
        
            acumulador_perda_ft += perda_ft.item()
        
        media_perda_ft = acumulador_perda_ft / len(carregador_treino)
    
        print(
            f"Fine-Tuning Época {indice_epoca+1}/{total_epocas_finetune} "
            f"| Perda Média: {media_perda_ft:.4f}"
        )

    print("Fine-Tuning concluído!")
    return


if __name__ == "__main__":
    app.run()
