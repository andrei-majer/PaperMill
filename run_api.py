import config, uvicorn
from interfaces.api.app import create_app

if __name__ == "__main__":
    config.ensure_api_token()
    config.validate_config()
    uvicorn.run(create_app(), host=config.API_HOST, port=config.API_PORT)
