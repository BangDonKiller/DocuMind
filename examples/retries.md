# Acme SDK 逾時與重試

AcmeClient 的預設請求逾時為 10 秒，可透過 timeout 參數調整。
HTTP 429 表示請求超過速率限制；請依照 Retry-After 標頭等待後再重試。
HTTP 500 和 503 是暫時性伺服器錯誤，可以使用指數退避重試。
建立訂單時，請提供 idempotency_key，避免重試產生重複訂單。
