
## 1. Arquitetura de Instalação (Offshore)

Haverá dois cenários de "Full Install" que se diferenciam principalmente pela configuração do Broker:

- **Harpia Edge:** Focado no processamento local e coleta.
    
- **Harpia Office:** Instalação padrão, **não utiliza Sauron**.
    
- **Diferencial:** O que define o tipo de instalação é o playbook `rabbitmq configure_office`.
    
    - **Ação:** Ajustar o playbook para que ele também realize a instalação completa do RabbitMQ.
        

---

## 2. Configuração de Armazenamento e Sync (MinIO)

A nova versão do Harpia Backend possui suporte nativo ao MinIO.

### No Backend do Edge (`.env`)

Adicionar as variáveis de ambiente para apontar o armazenamento para o Office:

Bash

```
# Configurações exclusivas EDGE
AWS_ACCESS_KEY_ID=minioadmin
AWS_SECRET_ACCESS_KEY=minioadmin
AWS_STORAGE_BUCKET_NAME=harpia-alerts
MINIO_ENDPOINT_URL=http://{{IP_WK_OFFICE}}:9000
```

### No Docker Compose (Office)

O serviço de storage será composto pelo MinIO e um espelhamento automático:

- **MinIO:** Expõe as portas `9000` (API) e `9011` (Console).
    
- **MinIO-Mirror:** Serviço auxiliar que executa um `mc mirror` constante da pasta `/alerts_videos` para o bucket `harpia-alerts`.
    

---

## 3. Sincronização de Clips (Rig -> Office)

Atualmente, as Rigs utilizam um serviço de sistema (`rsync`) para mover arquivos.

- **Fluxo atual:**
    
    1. O Sauron gera os clips em `/mnt/media/clips/` na Rig.
        
    2. O serviço `sync_files.sh` via `systemd` faz o rsync para o IP do Office em `/mnt/alerts_videos/`.
        
    3. O MinIO do Office consome esses vídeos para torná-los acessíveis via interface.
        
- **Proposta de Melhoria (Validar com Beni):**
    
    - Verificar se o **Sauron** pode enviar os clips diretamente para o Harpia/MinIO, eliminando a dependência do script de `rsync` manual e do serviço de sistema.
        

---

## 4. Configuração do Sauron (Contexto Clips)

O `.env` do Sauron deve ser ajustado para suportar a nova emissão de alertas e integração com o RabbitMQ.

**Principais parâmetros de Clipping e Alerta:**

- `ALERT_EMISSION_CLIENTS=rabbitmq,harpia_edge`
    
- `CLIPS_HALF_RANGE=15` (Define o tempo do vídeo antes/depois do evento).
    
- `CROP_EXPORTER_SAVE_LOCATION="/mnt/media/crops"`
    
- **Integração RabbitMQ:**
    
    - `RABBIT_HOST`: IP do Harpia.
        
    - `ALERT_METADATA_ROUTING_KEY=harpia.alerts.create.sync`
        

---

### Próximos Passos Sugeridos

- [ ] **Dev:** Alterar o playbook `configure_office` para incluir o setup do RabbitMQ.
    
- [ ] **Infra:** Validar o acesso SSH entre Rigs e Office para o script de rsync atual.
    
- [ ] **Reunião:** Consultar o Beni sobre a capacidade do Sauron de realizar o upload direto para o MinIO (S3 API).