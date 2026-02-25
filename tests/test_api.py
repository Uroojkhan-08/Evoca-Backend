"""
EVOCA — Integration Tests
Tests the full API flow: auth → profile → memories → people → chat
"""
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.core.database import create_all_tables, drop_all_tables


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_db():
    await create_all_tables()
    yield
    await drop_all_tables()


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


@pytest_asyncio.fixture
async def auth_headers(client):
    """Register a test user and return auth headers."""
    await client.post("/api/v1/auth/register", json={
        "full_name": "Tejas Srikanth",
        "email": "tejas.test@example.com",
        "password": "testpassword123",
        "city": "San Francisco",
    })
    res = await client.post("/api/v1/auth/login", json={
        "email": "tejas.test@example.com",
        "password": "testpassword123",
    })
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ── Auth Tests ────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_register(client):
    res = await client.post("/api/v1/auth/register", json={
        "full_name": "Test Patient",
        "email": "new.patient@example.com",
        "password": "password123",
    })
    assert res.status_code == 201
    data = res.json()
    assert "access_token" in data
    assert data["full_name"] == "Test Patient"


@pytest.mark.asyncio
async def test_register_duplicate_email(client, auth_headers):
    res = await client.post("/api/v1/auth/register", json={
        "full_name": "Duplicate",
        "email": "tejas.test@example.com",  # already exists
        "password": "password123",
    })
    assert res.status_code == 409


@pytest.mark.asyncio
async def test_login_success(client):
    # First register
    await client.post("/api/v1/auth/register", json={
        "full_name": "Login Test",
        "email": "login.test@example.com",
        "password": "mypassword",
    })
    res = await client.post("/api/v1/auth/login", json={
        "email": "login.test@example.com",
        "password": "mypassword",
    })
    assert res.status_code == 200
    assert "access_token" in res.json()


@pytest.mark.asyncio
async def test_login_wrong_password(client):
    res = await client.post("/api/v1/auth/login", json={
        "email": "tejas.test@example.com",
        "password": "wrongpassword",
    })
    assert res.status_code == 401


# ── Profile Tests ─────────────────────────────────────────────
@pytest.mark.asyncio
async def test_get_profile(client, auth_headers):
    res = await client.get("/api/v1/profile", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["full_name"] == "Tejas Srikanth"
    assert data["city"] == "San Francisco"


@pytest.mark.asyncio
async def test_update_profile_medical(client, auth_headers):
    res = await client.patch("/api/v1/profile", headers=auth_headers, json={
        "medical_conditions": [
            {"name": "Alzheimer's Disease", "severity": "moderate"},
            {"name": "High Blood Pressure", "severity": "mild"},
        ],
        "medications": [
            {"name": "Donepezil", "dose": "10mg", "frequency": "once daily"},
        ],
        "emergency_contact_name": "Priya Srikanth",
        "emergency_contact_phone": "+1-555-0100",
    })
    assert res.status_code == 200
    data = res.json()
    assert len(data["medical_conditions"]) == 2
    assert data["medical_conditions"][0]["name"] == "Alzheimer's Disease"


# ── Memory Tests ──────────────────────────────────────────────
@pytest.mark.asyncio
async def test_create_text_memory(client, auth_headers):
    res = await client.post("/api/v1/memories", headers=auth_headers, json={
        "title": "Morning Walk",
        "description": "Went for a walk in Golden Gate Park. Saw the ducks.",
        "location": "Golden Gate Park, San Francisco",
        "tags": ["outdoor", "morning", "peaceful"],
    })
    assert res.status_code == 201
    data = res.json()
    assert data["title"] == "Morning Walk"
    assert data["processing_status"] == "complete"
    assert data["vector_id"] is not None
    return data["id"]


@pytest.mark.asyncio
async def test_list_memories(client, auth_headers):
    res = await client.get("/api/v1/memories", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert "items" in data
    assert "total" in data
    assert isinstance(data["items"], list)


@pytest.mark.asyncio
async def test_get_memory_by_id(client, auth_headers):
    # Create first
    create_res = await client.post("/api/v1/memories", headers=auth_headers, json={
        "title": "Bali Vacation",
        "description": "A wonderful beach vacation in Bali.",
    })
    memory_id = create_res.json()["id"]

    # Fetch
    res = await client.get(f"/api/v1/memories/{memory_id}", headers=auth_headers)
    assert res.status_code == 200
    assert res.json()["title"] == "Bali Vacation"


@pytest.mark.asyncio
async def test_memory_not_found(client, auth_headers):
    res = await client.get("/api/v1/memories/nonexistent-id", headers=auth_headers)
    assert res.status_code == 404


@pytest.mark.asyncio
async def test_semantic_search(client, auth_headers):
    # Create some memories
    for title, desc in [
        ("Beach Party", "Fun time at the beach with friends"),
        ("Mountain Hike", "Climbed the mountain trail"),
        ("Birthday Cake", "Celebrated birthday with family"),
    ]:
        await client.post("/api/v1/memories", headers=auth_headers, json={
            "title": title, "description": desc
        })

    res = await client.get(
        "/api/v1/memories/search/semantic?q=outdoor+adventure+hiking",
        headers=auth_headers,
    )
    assert res.status_code == 200
    results = res.json()
    assert isinstance(results, list)
    if results:
        assert "score" in results[0]
        assert "memory" in results[0]


# ── People Tests ──────────────────────────────────────────────
@pytest.mark.asyncio
async def test_create_person(client, auth_headers):
    res = await client.post("/api/v1/people", headers=auth_headers, json={
        "full_name": "John Doe",
        "relationship_type": "close friend",
        "bio": "John is a long-time friend from college.",
        "phone": "+1-555-0101",
        "interactions": [
            {
                "date": "2024-09-12",
                "topic": "Vacation Plans",
                "notes": "Discussed upcoming trip to Bali.",
            }
        ],
    })
    assert res.status_code == 201
    data = res.json()
    assert data["full_name"] == "John Doe"
    assert len(data["interactions"]) == 1
    return data["id"]


@pytest.mark.asyncio
async def test_list_people(client, auth_headers):
    res = await client.get("/api/v1/people", headers=auth_headers)
    assert res.status_code == 200
    assert isinstance(res.json(), list)


@pytest.mark.asyncio
async def test_add_interaction(client, auth_headers):
    # Create person
    create_res = await client.post("/api/v1/people", headers=auth_headers, json={
        "full_name": "Jane Smith",
        "relationship_type": "colleague",
    })
    person_id = create_res.json()["id"]

    # Add interaction
    res = await client.post(
        f"/api/v1/people/{person_id}/interactions",
        headers=auth_headers,
        json={
            "date": "2024-10-01",
            "topic": "Work Meeting",
            "notes": "Reviewed Q3 project status together.",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["interactions"]) >= 1


# ── Chat Tests ────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_chat_requires_auth(client):
    res = await client.post("/api/v1/chat", json={"message": "Who am I?"})
    assert res.status_code == 403


@pytest.mark.asyncio
async def test_get_chat_history_empty(client, auth_headers):
    res = await client.get("/api/v1/chat/history", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert "messages" in data
    assert "total" in data


@pytest.mark.asyncio
async def test_health_check(client):
    res = await client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


# ── Unauthorized Access Tests ─────────────────────────────────
@pytest.mark.asyncio
async def test_cannot_access_other_users_memory(client):
    # Register two users
    r1 = await client.post("/api/v1/auth/register", json={
        "full_name": "User One", "email": "user1@test.com", "password": "pass1234"
    })
    r2 = await client.post("/api/v1/auth/register", json={
        "full_name": "User Two", "email": "user2@test.com", "password": "pass1234"
    })

    token1 = r1.json()["access_token"]
    token2 = r2.json()["access_token"]
    h1 = {"Authorization": f"Bearer {token1}"}
    h2 = {"Authorization": f"Bearer {token2}"}

    # User 1 creates a memory
    m = await client.post("/api/v1/memories", headers=h1, json={
        "title": "Private Memory",
        "description": "Only for user 1",
    })
    memory_id = m.json()["id"]

    # User 2 tries to access it
    res = await client.get(f"/api/v1/memories/{memory_id}", headers=h2)
    assert res.status_code == 404
