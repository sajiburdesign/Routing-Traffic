import os
import sqlite3
import secrets
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

DB_PATH = Path(os.getenv("TELEMETRY_DB", "telemetry.sqlite3")).expanduser()
GPS_API_KEY = os.getenv("GPS_API_KEY", "").strip()

app = FastAPI(
    title="Live Traffic Vehicle Telemetry API",
    version="1.1.0",
    description="GPS ingestion, latest vehicle positions, history and WebSocket updates.",
)


@contextmanager
def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA journal_mode = WAL")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gps_points (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                speed_kmph REAL,
                heading_deg REAL,
                timestamp TEXT NOT NULL,
                received_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_gps_vehicle_timestamp "
            "ON gps_points(vehicle_id, timestamp)"
        )


@app.on_event("startup")
def startup_event():
    init_db()


class GPSUpdate(BaseModel):
    vehicle_id: str = Field(min_length=1, max_length=100)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timestamp: Optional[datetime] = None
    speed_kmph: Optional[float] = Field(default=None, ge=0, le=400)
    heading_deg: Optional[float] = Field(default=None, ge=0, le=360)


class ConnectionManager:
    def __init__(self):
        self.active: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active.add(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active.discard(websocket)

    async def broadcast(self, payload: dict):
        stale = []
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


manager = ConnectionManager()


def check_key(x_api_key: Optional[str]):
    if not GPS_API_KEY:
        raise HTTPException(status_code=503, detail="GPS_API_KEY is not configured on the server")
    if not x_api_key or not secrets.compare_digest(x_api_key, GPS_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def latest_rows():
    with db() as conn:
        rows = conn.execute(
            """
            SELECT p.*
            FROM gps_points AS p
            JOIN (
                SELECT vehicle_id, MAX(id) AS latest_id
                FROM gps_points
                GROUP BY vehicle_id
            ) AS latest ON latest.latest_id = p.id
            ORDER BY p.vehicle_id
            """
        ).fetchall()
    return [dict(row) for row in rows]


@app.get("/health")
def health():
    return {"status": "ok", "service": "vehicle-telemetry"}


@app.post("/gps", status_code=201)
async def receive_gps(
    update: GPSUpdate,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    check_key(x_api_key)
    event_time = update.timestamp or datetime.now(timezone.utc)
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)
    event_time = event_time.astimezone(timezone.utc)
    received_at = datetime.now(timezone.utc).isoformat()

    record = {
        "vehicle_id": update.vehicle_id.strip(),
        "latitude": update.latitude,
        "longitude": update.longitude,
        "speed_kmph": update.speed_kmph,
        "heading_deg": update.heading_deg,
        "timestamp": event_time.isoformat(),
        "received_at": received_at,
    }

    with db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO gps_points
            (vehicle_id, latitude, longitude, speed_kmph, heading_deg, timestamp, received_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["vehicle_id"], record["latitude"], record["longitude"],
                record["speed_kmph"], record["heading_deg"],
                record["timestamp"], record["received_at"],
            ),
        )
        record["id"] = cursor.lastrowid

    await manager.broadcast(record)
    return {"accepted": True, "record": record}


@app.get("/vehicles/latest")
def get_latest_vehicles():
    # Use event timestamp, not insertion order: delayed GPS packets can arrive late.
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, vehicle_id, latitude, longitude, speed_kmph, heading_deg,
                   timestamp, received_at
            FROM (
                SELECT p.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY vehicle_id
                           ORDER BY julianday(timestamp) DESC, id DESC
                       ) AS rn
                FROM gps_points AS p
            )
            WHERE rn = 1
            ORDER BY vehicle_id
            """
        ).fetchall()
    return {"vehicles": [dict(row) for row in rows]}


@app.get("/vehicles/{vehicle_id}/history")
def vehicle_history(vehicle_id: str, limit: int = 500):
    limit = max(1, min(limit, 5000))
    with db() as conn:
        rows = conn.execute(
            """
            SELECT * FROM gps_points
            WHERE vehicle_id = ?
            ORDER BY julianday(timestamp) DESC, id DESC
            LIMIT ?
            """,
            (vehicle_id, limit),
        ).fetchall()
    return {"vehicle_id": vehicle_id, "points": [dict(row) for row in rows]}


@app.websocket("/ws/vehicles")
async def vehicle_stream(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Send current positions immediately after connection.
        await websocket.send_json({"type": "snapshot", "vehicles": latest_rows()})
        while True:
            # Clients may send a lightweight ping; broadcasts are pushed independently.
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)
