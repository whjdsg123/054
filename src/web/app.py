import os
import sys
from flask import Flask
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config


def create_app(config_name: str = 'development') -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(Config.BASE_DIR, 'templates'),
        static_folder=os.path.join(Config.BASE_DIR, 'static')
    )
    
    app.config.from_object(Config)
    app.config['MAX_CONTENT_LENGTH'] = Config.MAX_CONTENT_LENGTH
    app.config['UPLOAD_FOLDER'] = Config.UPLOAD_DIR
    app.config['RESULT_FOLDER'] = Config.RESULT_DIR
    app.config['SECRET_KEY'] = Config.SECRET_KEY
    
    CORS(app, supports_credentials=True)
    
    Config.create_directories()
    
    with app.app_context():
        from src.web.routes import main_bp
        from src.web.api import api_bp
        
        app.register_blueprint(main_bp)
        app.register_blueprint(api_bp, url_prefix='/api')
    
    return app
