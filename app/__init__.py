"""
Application Flask - Initialisation
"""

from flask import Flask
from flask_cors import CORS

def create_app():
    app = Flask(__name__)
    CORS(app)
    
    # Configuration
    app.config['SECRET_KEY'] = 'your-secret-key-here'
    app.config['JSON_SORT_KEYS'] = False
    
    # Enregistrer les routes
    from app.views import routes
    routes.register_routes(app)
    
    return app
