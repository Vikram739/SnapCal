"""ORM models. The schema itself lives in migrations/."""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import ARRAY, BigInteger, DateTime, ForeignKey, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import EMBEDDING_DIM


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    telegram_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    daily_target_kcal: Mapped[int | None]
    plate_cm: Mapped[float | None]
    # What the next text answers: "grams", "food", "fat_amount", "fat_kind" or "add".
    awaiting_kind: Mapped[str | None]
    awaiting_item_id: Mapped[int | None] = mapped_column(BigInteger)
    awaiting_meal_id: Mapped[int | None] = mapped_column(BigInteger)
    last_fat_amount: Mapped[str | None]
    last_fat_kind: Mapped[str | None]


class Food(Base):
    __tablename__ = "foods"
    fdc_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    description: Mapped[str]
    kcal: Mapped[float]
    protein: Mapped[float]
    fat: Mapped[float]
    carbs: Mapped[float]
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))


class FoodPortion(Base):
    __tablename__ = "food_portions"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    fdc_id: Mapped[int] = mapped_column(ForeignKey("foods.fdc_id"))
    description: Mapped[str]
    gram_weight: Mapped[float]


class Meal(Base):
    __tablename__ = "meals"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.telegram_id"))
    file_id: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    status: Mapped[str]  # "asking" (open questions) or "done"
    confirmed: Mapped[bool] = mapped_column(default=False)
    message_id: Mapped[int | None] = mapped_column(BigInteger)  # the photo message
    needs_fat: Mapped[str | None]  # the open oil question: "amount" or "kind"
    fat_amount: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    items: Mapped[list["MealItem"]] = relationship(
        order_by="MealItem.id", lazy="selectin", cascade="all, delete-orphan", passive_deletes=True
    )


class MealItem(Base):
    __tablename__ = "meal_items"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    meal_id: Mapped[int] = mapped_column(ForeignKey("meals.id"))
    name: Mapped[str]
    cooking_method: Mapped[str]
    grams: Mapped[float]
    amount: Mapped[str | None]  # what the user entered, for example "2 tbsp"
    confidence: Mapped[float]
    needs_grams: Mapped[bool] = mapped_column(default=False)
    needs_food: Mapped[bool] = mapped_column(default=False)
    food_options: Mapped[list[int]] = mapped_column(ARRAY(BigInteger), default=list)
    user_confirmed: Mapped[bool] = mapped_column(default=False)
    fdc_id: Mapped[int | None] = mapped_column(ForeignKey("foods.fdc_id"))
    kcal: Mapped[float | None]
    protein: Mapped[float | None]
    fat: Mapped[float | None]
    carbs: Mapped[float | None]


class PhotoJob(Base):
    __tablename__ = "photo_jobs"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(BigInteger)
    file_id: Mapped[str]
    message_id: Mapped[int | None] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(default="queued")  # "queued", "running" or "failed"
    attempts: Mapped[int] = mapped_column(default=0)


class ProcessedUpdate(Base):
    __tablename__ = "processed_updates"
    update_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
