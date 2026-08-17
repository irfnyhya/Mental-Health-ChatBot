from ChatbotWebsite import create_app, db

app = create_app()

try:
    with app.app_context():
        db.create_all()
except Exception:
    # SQLite on a read-only filesystem should not take the whole site down.
    pass

if __name__ == "__main__":
    app.run(debug=True)
