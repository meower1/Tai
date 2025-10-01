# Nginx Configuration Fix for Elasticsearch

## Problem

The Elasticsearch Python client was failing with error:

```
The client noticed that the server is not Elasticsearch and we do not support this unknown product
```

## Root Cause

The nginx configuration was hiding the `X-Elastic-Product` header using:

```nginx
proxy_hide_header X-Elastic-Product;
```

The Elasticsearch Python client (v8.14.0+) requires this header to verify it's connecting to an actual Elasticsearch server.

## Solution

### 1. Update Nginx Configuration

On your server where nginx is running, edit the Elasticsearch proxy configuration:

```bash
sudo nano /etc/nginx/sites-available/es.meower1.dev
```

**Remove or comment out** the line that hides the header:

```nginx
# BEFORE (incorrect):
proxy_hide_header X-Elastic-Product;

# AFTER (correct):
# proxy_hide_header X-Elastic-Product;  # COMMENTED OUT
```

Or simply delete that line entirely.

### 2. Reload Nginx

After making the change:

```bash
# Test the configuration
sudo nginx -t

# If test passes, reload nginx
sudo systemctl reload nginx
```

### 3. Verify the Fix

Test that the header is now being passed through:

```bash
curl -I https://es.meower1.dev -u elastic:YOUR_PASSWORD | grep -i "x-elastic"
```

You should see:

```
x-elastic-product: Elasticsearch
```

### 4. Restart Your Application

After fixing nginx, restart your Docker containers:

```bash
docker compose down
docker compose up --build -d
```

## Security Considerations

The Python code has been updated to follow best practices:

✅ **SSL certificate verification enabled** (`verify_certs=True`)  
✅ **Proper authentication** using basic_auth  
✅ **Reasonable timeouts** (30s with retry logic)  
✅ **No unnecessary SSL warnings suppression**

The `X-Elastic-Product` header is safe to expose - it only identifies the product type, not sensitive information.

## Testing

After applying the fix, test with a simple query:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "chat_id": "test",
    "messages": [{"type": "text", "content": "ping"}]
  }'
```

Expected response:

```json
{
  "message": "pong",
  "base_random_keys": null,
  "member_random_keys": null
}
```

Check logs for successful Elasticsearch connection:

```bash
docker compose logs api | grep -i elasticsearch
```

You should see:

```
INFO | app.services.product_search | Elasticsearch client initialized for search agent
```

And NO errors about "unknown product".

## Complete Nginx Configuration

See the corrected full nginx configuration in the main chat for reference.
