"""用户认证路由（PBKDF2 密码注册/登录 + HttpOnly HMAC Cookie 与 Bearer 令牌双支持）。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from app.db import sign_session_token, verify_session_token

router = APIRouter(prefix="/api/auth", tags=["auth"])


class AuthCredentials(BaseModel):
    username: str = Field(min_length=2, max_length=48)
    password: str = Field(min_length=4, max_length=128)


def get_current_user(request: Request) -> dict[str, Any]:
    """统一鉴权依赖：个人本地免密模式下自动直连本机默认账号；开启 require_auth 时校验 Cookie / Bearer。"""
    settings = request.app.state.web_settings
    db = request.app.state.db
    token = request.cookies.get(settings.cookie_name)
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

    if token:
        parsed = verify_session_token(token, settings.session_secret)
        if parsed is not None:
            user = db.get_user(parsed["user_id"])
            if user is not None:
                return user

    if not getattr(settings, "require_auth", True):
        return db.get_or_create_default_local_user()

    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="未登录或会话已过期，请先登录。")
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效或过期的认证令牌。")


@router.post("/register")
def register(payload: AuthCredentials, request: Request, response: Response) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.web_settings
    try:
        user = db.create_user(payload.username, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    token = sign_session_token(user["user_id"], user["username"], settings.session_secret, settings.session_ttl_seconds)
    response.set_cookie(
        key=settings.cookie_name,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=settings.session_ttl_seconds,
    )
    return {"status": "ok", "user": user, "token": token}


@router.post("/login")
def login(payload: AuthCredentials, request: Request, response: Response) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.web_settings
    user = db.authenticate_user(payload.username, payload.password)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误。")

    token = sign_session_token(user["user_id"], user["username"], settings.session_secret, settings.session_ttl_seconds)
    response.set_cookie(
        key=settings.cookie_name,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=settings.session_ttl_seconds,
    )
    return {"status": "ok", "user": user, "token": token}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict[str, str]:
    settings = request.app.state.web_settings
    response.delete_cookie(key=settings.cookie_name)
    return {"status": "ok"}


@router.get("/me")
def me(request: Request, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    settings = request.app.state.web_settings
    return {
        "status": "ok",
        "user": user,
        "auth_enabled": bool(getattr(settings, "require_auth", True)),
    }
