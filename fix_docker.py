import sys

def fix_docker_compose():
    try:
        with open("docker-compose.yml", "r", encoding="utf-8") as f:
            content = f.read()

        replaces = [
            ("./scripts/init_db.sql", "./init_db.sql"),
            ("context: ./kafka", "context: ."),
            ("context: ./flink", "context: ."),
            ("context: ./ml-service", "context: ."),
            ("context: ./monitoring", "context: ."),
            ("./ml-service/models", "./models"),
            ("./monitoring/prometheus.yml", "./prometheus.yml"),
            ("./monitoring/alert_rules.yml", "./alert_rules.yml"),
            ("./monitoring/alertmanager.yml", "./alertmanager.yml"),
            ("      - ./monitoring/grafana/dashboards:/etc/grafana/provisioning/dashboards\n      - ./monitoring/grafana/datasources:/etc/grafana/provisioning/datasources", "")
        ]

        for src, dst in replaces:
            content = content.replace(src, dst)

        ui_block = """
  # ─────────────────────────────────────────────
  # LAYER 5: Web Dashboard
  # ─────────────────────────────────────────────
  web-ui:
    build:
      context: ./web-ui
      dockerfile: Dockerfile
    networks: [fraud-net]
    ports:
      - "8080:80"
    depends_on:
      - fraud-detector
    restart: unless-stopped
"""
        if "web-ui:" not in content:
            content += ui_block

        with open("docker-compose.yml", "w", encoding="utf-8") as f:
            f.write(content)
            
        print("Successfully updated docker-compose.yml paths and added web-ui service.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    fix_docker_compose()
