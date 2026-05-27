import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import ForeignKey, String, Text, create_engine, func
from sqlalchemy.orm import (DeclarativeBase, Mapped, Session, mapped_column,
                            relationship)

from config import load_config

AppConfig= load_config()


DB__DIR = AppConfig.database.directory
DB_NAME = AppConfig.database.name

DATABASE_DIR = Path(DB__DIR)
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_URL = AppConfig.database.connection_string

engine = create_engine(DATABASE_URL)


class Base(DeclarativeBase):
    pass

def utc_now():
    return datetime.now(timezone.utc)


def generate_file_hash(filepath: str) -> str:
    """Reads a file in chunks and generates a SHA-256 hash."""
    
    hasher = hashlib.sha256()
    
    # Open the file in 'rb' (read binary) mode
    try:
        with open(filepath, 'rb') as file:
            chunk = file.read(65536)
            while len(chunk) > 0:
                hasher.update(chunk)
                chunk = file.read(65536)
                
        return hasher.hexdigest()
        
    except FileNotFoundError:
        return "file_not_found_error"

class Dataset(Base):
    __tablename__ = "datasets"  

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(200), default="Untitled")
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now)
    versions: Mapped[list["DatasetVersion"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan",
        order_by="DatasetVersion.version_number"
    )

    def __repr__(self) -> str:
        return f"<Dataset(id={self.id}, title='{self.filename}')>"

class DatasetVersion(Base):
    __tablename__ = "dataset_versions" 

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique =True)
    version_number: Mapped[int] = mapped_column(nullable= False)
    row_count: Mapped[int] = mapped_column(nullable= False)
    column_count: Mapped[int] = mapped_column(nullable= False)
    columns_json: Mapped[str] = mapped_column(Text)
    uploaded_at: Mapped[datetime] = mapped_column(default=utc_now)

    dataset: Mapped["Dataset"] = relationship(
        back_populates="versions",
    )
    sessions: Mapped[list["AnalysisSession"]] = relationship(
        back_populates="dataset_version",
    )

    def __repr__(self) -> str:
        return f"<DatasetVersion(id={self.id},  version_number = {self.version_number})>"

class AnalysisSession(Base):
    __tablename__ = "analysis_sessions" 

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    version_id: Mapped[int | None] = mapped_column(ForeignKey("dataset_versions.id"), nullable=True)
    anonymous_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    started_at: Mapped[datetime] = mapped_column(default=utc_now)
    completed_at: Mapped[datetime| None] = mapped_column(default=None, nullable= True)
    
    dataset_version: Mapped["DatasetVersion"] = relationship(
        back_populates="sessions",
    )

    audit_logs: Mapped[list["AuditLog"]] = relationship(
        back_populates="session", cascade="all, delete-orphan",
        order_by="AuditLog.created_at"
    )

    chat_messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session", cascade="all, delete-orphan",
        order_by="ChatMessage.created_at"
    )
    
    def __repr__(self) -> str:
        return f"<AnalysisSession(id={self.id},  completed_at = {self.completed_at})>"

class AuditLog(Base):
    __tablename__ = "audit_logs" 

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("analysis_sessions.id"))
    event_type: Mapped[str] = mapped_column(String(20))
    tool_name: Mapped[str | None] = mapped_column(String(100), nullable= True)
    content: Mapped[str] = mapped_column(Text)
    result: Mapped[str] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utc_now, nullable= True)

    session: Mapped["AnalysisSession"] = relationship(back_populates="audit_logs")
    def __repr__(self) -> str:
        return f"<AuditLog(id={self.id},  event_type= {self.event_type}, content= {self.content})>"


class ChatMessage(Base):
    """User-visible conversation history. Separate from AuditLog which is for debugging."""
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("analysis_sessions.id"))
    role: Mapped[str] = mapped_column(String(20))  # "user" or "assistant"
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)

    session: Mapped["AnalysisSession"] = relationship(back_populates="chat_messages")

    def __repr__(self) -> str:
        return f"<ChatMessage(id={self.id}, role={self.role}, session_id={self.session_id})>"


def create_tables() -> None:
    """Create all tables. Safe to call multiple times."""
    Base.metadata.create_all(bind=engine)

def get_session() -> Session:
    return Session(bind=engine)


def create_or_get_dataset(filename: str = "Untitled") -> Dataset:
    session = get_session()
    try:
        dataset = session.query(Dataset).filter(Dataset.filename == filename).first()
        if dataset:
            return dataset
        else:
            dataset = Dataset(filename=filename)
            session.add(dataset)
            session.commit()
            session.refresh(dataset)
            return dataset
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_version(dataset_id: int, file_hash: str,  row_count: int, column_count: int, columns_json: str) -> DatasetVersion:
    """Creates a new version record for an uploaded file."""
    session = get_session()
    try:
        existing_version = session.query(DatasetVersion).filter(
            DatasetVersion.dataset_id == dataset_id,
            DatasetVersion.file_hash == file_hash
        ).first()
        if existing_version:
            return existing_version

        current_version_count = session.query(func.count(DatasetVersion.id)).filter(
            DatasetVersion.dataset_id == dataset_id
        ).scalar()

        next_version_number = current_version_count +1

        version = DatasetVersion(
            dataset_id=dataset_id,
            file_hash=file_hash,
            version_number = next_version_number,
            row_count=row_count,
            column_count=column_count,
            columns_json=columns_json
        )
        session.add(version)
        session.commit()
        session.refresh(version)
        return version
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def start_session(version_id: int | None = None, anonymous_id: str | None = None) -> AnalysisSession:
    """Starts a new analysis chat session."""
    session = get_session()
    try:
        new_session = AnalysisSession(
            version_id=version_id,
            anonymous_id=anonymous_id,
        )
        session.add(new_session)
        session.commit()
        session.refresh(new_session)
        return new_session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def log_event(session_id, event_type, content, tool_name=None, result=None):
    session = get_session()
    try:
        entry = AuditLog(
            session_id=session_id,
            event_type=event_type,
            tool_name=tool_name,
            content=content,
            result=result,
        )
        session.add(entry)
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def complete_session(session_id: int) -> None:
    session = get_session()
    try:
        analysis_session = session.query(AnalysisSession).filter(AnalysisSession.id == session_id).first()
        if analysis_session:
            analysis_session.completed_at = utc_now()
            session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════
# NEW: Chat History & Session Reconnection
# ═══════════════════════════════════════════════════════════

def save_chat_message(session_id: int, role: str, content: str) -> ChatMessage:
    """Save a user or assistant message to the chat history."""
    session = get_session()
    try:
        msg = ChatMessage(
            session_id=session_id,
            role=role,
            content=content,
        )
        session.add(msg)
        session.commit()
        session.refresh(msg)
        return msg
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_chat_history(session_id: int) -> list[dict]:
    """Return ordered chat messages for a session."""
    session = get_session()
    try:
        messages = (
            session.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at)
            .all()
        )
        return [
            {
                "role": msg.role,
                "content": msg.content,
                "created_at": msg.created_at.isoformat() if msg.created_at else None,
            }
            for msg in messages
        ]
    finally:
        session.close()


def get_sessions_for_user(anonymous_id: str) -> list[dict]:
    """Return all sessions belonging to a browser UUID."""
    session = get_session()
    try:
        sessions = (
            session.query(AnalysisSession)
            .filter(AnalysisSession.anonymous_id == anonymous_id)
            .order_by(AnalysisSession.started_at.desc())
            .all()
        )
        results = []
        for s in sessions:
            # Get the filenames associated with this session
            files = []
            if s.dataset_version and s.dataset_version.dataset:
                files.append(s.dataset_version.dataset.filename)

            results.append({
                "id": s.id,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "completed_at": s.completed_at.isoformat() if s.completed_at else None,
                "files": files,
            })
        return results
    finally:
        session.close()


def cleanup_old_sessions(max_age_hours: int = 72) -> int:
    """Delete sessions older than max_age_hours. Returns count of deleted sessions."""
    session = get_session()
    try:
        cutoff = utc_now() - timedelta(hours=max_age_hours)
        old_sessions = (
            session.query(AnalysisSession)
            .filter(AnalysisSession.started_at < cutoff)
            .all()
        )
        count = len(old_sessions)
        for s in old_sessions:
            session.delete(s)
        session.commit()
        return count
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
