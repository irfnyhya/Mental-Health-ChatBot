import os

# Config class to store all the configuration variables


class Config:
    DEBUG = False
    SECRET_KEY = os.environ.get("SECRET_KEY") or "dev-secret-key-change-me"
    # Vercel's filesystem is read-only except /tmp. Local runs keep sqlite in the project.
    if os.environ.get("VERCEL"):
        _default_db = "sqlite:////tmp/users.db"
    else:
        _default_db = "sqlite:///users.db"
    SQLALCHEMY_DATABASE_URI = os.environ.get("SQLALCHEMY_DATABASE_URI") or _default_db
    # SQLALCHEMY_DATABASE_URI = 'mysql+pymysql://root:password@localhost/users' #mysql
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MAIL_SERVER = "smtp.gmail.com"
    MAIL_PORT = 587
    MAIL_USE_TLS = True
    MAIL_USE_SSL = False
    MAIL_USERNAME = os.environ.get("MAIL_USERNAME")
    MAIL_PASSWORD = os.environ.get("MAIL_PASSWORD")
