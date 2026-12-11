# Acme SDK 驗證

Acme SDK 使用 API 金鑰驗證請求。請將金鑰存放在環境變數 ACME_API_KEY，不要提交到版本控制。
建立 AcmeClient 時，SDK 會從 ACME_API_KEY 環境變數讀取金鑰。
若金鑰外洩，請在管理後台撤銷舊金鑰並建立新金鑰。

回應 401 表示金鑰無效或已撤銷，請先檢查使用的金鑰。
