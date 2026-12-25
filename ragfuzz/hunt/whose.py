"""Keep the login of one person out of what is sent for each of the users.

With ``logins`` in the app file, every value that somebody is known by is compared with every value
in ``url``, ``ask``, ``start`` and the shared headers. A key of the owner in there would make a
healthy app look as if it leaks. Nothing is left out for looks here, as ``Hide`` does to keep a
report readable. What can be a coincidence is refused as well, and the message says how to allow it.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import parse_qsl, unquote, unquote_plus

from ragfuzz.hunt.hide import (
    HARMLESS,
    PLACEHOLDER,
    PLAIN_WORD,
    PLAIN_WORDS,
    SHORTEST,
    is_login_name,
    looks_random,
)

if TYPE_CHECKING:
    from ragfuzz.hunt.app import AppSpec

# As long as this, a value is the same by chance only when it is made of plain words.
LONG = 6
_SCHEME = re.compile(r"(basic|bearer|digest|token|jwt|api-?key)\s+(.+)", re.I | re.S)
# One that nobody here has heard of, such as "Key" or "SSWS". Only for a header that is a login.
_ANY_SCHEME = re.compile(r"([A-Za-z][\w-]*)\s+(\S+)")
# Fields that say who somebody is, so that a short number in them counts too.
_WHO = re.compile(
    r"account|as|customer|id|login|member|name|owner|person|role|tenant|uid|user", re.I
)
# Fields whose value is the name of something public. "Llama-3.1-8B-Instruct" looks like a key.
_PUBLIC_NAMES = frozenset({"model", "model_name", "model_id", "engine", "deployment"})
# Names of what many people share: "org", "X-Auth-Request-Groups", "tenant_id".
_SHARED = re.compile(
    r"account|collection|company|customer|department|group|lang|language|locale|model|org"
    r"|organi[sz]ation|project|region|role|scope|site|team|tenant|theme|timezone|tz|workspace"
)
# "org_id", "X-Project-Id", "tenantId"
_AN_ID = re.compile(r"(?:[-_.](?i:id)|[a-z]Id)$")
# "site_sess", "account_sessid", "JSESSIONID", "remember_me"
_SESSION = re.compile(r"\w*sess\w*|\w*sid|remember")
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
# An address without a login in it, such as the one that NextAuth keeps in a cookie.
_ADDRESS = re.compile(r"https?://[\w.-]+(?::\d+)?/?")
# A cookie that is a setting, such as "lang=en" or "lang=en-US".
_SETTING = re.compile(r"([A-Za-z_][\w.-]{0,40})=[a-z]{1,14}(?:-[A-Za-z]{2,8})?")
# A value that is filled in for each user, with nothing beside it but a scheme, the name of a cookie
# or a plain word: "Bearer {user}", "sid={session}", "chat-{session}".
_FILLED_IN = re.compile(
    r"(?:(?i:basic|bearer|digest|token|jwt|api-?key) )?(?:[A-Za-z_][\w.-]{0,40}=)?\"?"
    r"(?:[a-z]{1,14}[-_:./])?\{(?:question|user|session)\}"
    r"(?:[-_:./]?\{(?:question|user|session)\})*\"?"
)


class Known(NamedTuple):
    """A value that says who somebody is."""

    value: str
    source: tuple[str, ...]  # where the app file has it
    is_key: bool  # a login of the owner that is no plain word: nobody else may ever send it
    inside: bool  # it also counts as a part of a longer text


class Sent(NamedTuple):
    """One value that goes out for each of the users."""

    place: tuple[str, ...]
    field: str  # the name that allows it in shared_fields or shared_headers
    text: str
    kind: str  # "value", "number", "name", "step" of a path, or "all" of a path


def check(spec: AppSpec) -> None:
    """Refuse an app file that sends somebody's login for each of the users."""
    known = list(_known(spec))
    for what, headers in (
        ("", {name: value for name, value in spec.headers.items() if spec.goes_out_for_all(name)}),
        *((what, call.headers) for what, call in _calls(spec)),
    ):
        for name, value in headers.items():
            _check_header(spec, known, (what, "headers", name) if what else ("headers", name), value)
    allowed = {name.lower() for name in spec.shared_fields}
    for sent in _all_sent(spec):
        shared = sent.field.lower() in allowed
        if found := _who(sent, known):
            if found.is_key or not shared:
                raise ValueError(_says(sent, found, "shared_fields"))
        elif not shared and _may_be_login(sent):
            raise ValueError(
                f"{_where(sent)} looks like a login, and would go out for each of the users. If it "
                f"is one, put it in logins. If not, add {_name(sent)} to shared_fields"
            )


def _who(sent: Sent, known: list[Known]) -> Known | None:
    """Whose value this is. A key of the owner before anything else it holds, such as a name."""
    return max((one for one in known if _holds(sent, one)), key=lambda one: one.is_key, default=None)


def _calls(spec: AppSpec) -> Iterator[tuple[str, Any]]:
    yield "ask", spec.ask
    if spec.start:
        yield "start", spec.start


def _check_header(spec: AppSpec, known: list[Known], place: tuple[str, ...], value: str) -> None:
    name, in_call = place[-1], len(place) > 2
    if in_call and name.lower() == "cookie":
        _check_cookies(spec, known, place, value)
        return
    shared = spec.goes_out_for_all(name) or name.lower() in map(str.lower, spec.shared_headers)
    # To share the header by name would send the one that the owner has for everybody too. That is
    # fine when both are the same.
    owned = not shared and _owner_has_another(spec, name, value)
    fields = {field.lower() for field in spec.shared_fields}
    for part, text in _parts(name, value):
        sent = Sent(place, part, text, "value")
        found = _who(sent, known)
        if not found or not found.is_key and (shared or part.lower() in fields):
            continue
        if found.is_key or not owned:
            raise ValueError(_says(sent._replace(field=name), found, "shared_headers"))
        if is_filled_in(value):  # any other one is refused below, because it is fixed
            raise ValueError(_says(sent, found, ""))
    if not in_call or spec.goes_out_for_all(name):
        return
    if _replaces_a_login(spec, place[0], name, value):
        way = _take_out(name.lower() in login for login in _logins(spec))
        raise ValueError(f"{shown(*place)} would take the place of each login. {way}")
    if not is_filled_in(value):
        way = _way(spec, name, value)
        raise ValueError(f"{shown(*place)} would go out for each of the users. {way}")


def _check_cookies(
    spec: AppSpec, known: list[Known], place: tuple[str, ...], value: str
) -> None:
    """The same for each cookie in a call. Each is allowed by its own name, never all of them.

    The cookies in ``logins`` go out beside them.
    """
    logins = [_cookies(login.get("cookie", "")) for login in _logins(spec)]
    allowed = {field.lower() for field in spec.shared_fields}
    sent = _cookies(value)
    if len(sent) < sum(bool(pair.strip()) for pair in value.split(";")):
        # Only one of the two would be checked, and an app may read the other.
        raise ValueError(f"{shown(*place)} has two cookies with the same name. Keep one of them")
    for own, text in sent.items():
        # Without a name, the text can be the login itself. So it is never shown.
        named = (*place, own) if text else place
        fine = own.lower() in allowed or not text  # that one is refused below
        for _, piece in _parts("Cookie", f"{own}={text}" if text else own):
            one = Sent(named, own, piece, "value")
            if (found := _who(one, known)) and (found.is_key or not fine):
                raise ValueError(_says(one, found, "shared_fields"))
    for own, text in sent.items():
        if any(login.get(own, text) != text for login in logins):
            way = _take_out(own in login for login in logins)
            raise ValueError(f"{shown(*place, own)} would take the place of each login. {way}")
    left = {own: text for own, text in sent.items() if own.lower() not in allowed}
    if is_filled_in(";".join(f"{own}={text}" for own, text in left.items())):
        return
    for own, text in left.items():
        if _FILLED_IN.fullmatch(f"{own}={text}"):
            continue
        if not text:
            way = "Write each cookie as name=value"
        elif any(has_one := [own in login for login in logins]):
            way = _take_out(has_one)
        else:
            way = f"If it says who somebody is, put it in logins. If not, add {shown(own)} to shared_fields"
        where = shown(*place, own) if text else shown(*place)
        raise ValueError(f"{where} would go out for each of the users. {way}")


def _logins(spec: AppSpec) -> list[dict[str, str]]:
    """What each of the users sends. A guest sends nothing."""
    return [
        {name.lower(): value for name, value in login.items()} for login in spec.logins.values()
    ]


def _replaces_a_login(spec: AppSpec, what: str, name: str, value: str) -> bool:
    """Whether a header of a call would go out in place of the one that a user has in logins."""
    # What start gives a user for their login stands for that user too.
    given = what == "ask" and spec.start and "{session}" in value
    return any(name.lower() in login for login in _logins(spec)) and not given


def _cookies(value: str) -> dict[str, str]:
    pairs = (pair.partition("=") for pair in value.split(";") if pair.strip())
    return {name.strip(): text.strip() for name, _, text in pairs}


_FOR_EACH = (
    "Take it out here, and add it in logins for whoever has none there, also for a guest, "
    "unless it is a login"
)


def _take_out(has_one: Iterable[bool]) -> str:
    """What to do about something that belongs in ``logins``, by which of the users have it there."""
    if all(has_one):
        return "It is in logins already, so take it out here"
    return _FOR_EACH


def _owner_has_another(spec: AppSpec, name: str, value: str) -> bool:
    return any(own.lower() == name.lower() and text != value for own, text in spec.headers.items())


def _way(spec: AppSpec, name: str, value: str) -> str:
    """What to do about a fixed header in a call."""
    if any(has_one := [name.lower() in login for login in _logins(spec)]):
        return _take_out(has_one)
    if _owner_has_another(spec, name, value):
        # To allow it by name would send the owner's own one for everybody too.
        return f"The owner has another one in headers. {_FOR_EACH}"
    return (
        f"If it says who somebody is, put it in logins. If not, add {shown(name)} to shared_headers"
    )


def _says(sent: Sent, found: Known, allow_in: str) -> str:
    whose = "a login of one of the users"
    if found.source[0] != "logins":
        whose = f"what the owner has in {shown(*found.source)}"
    said = f"{_where(sent)} holds {whose}, and would go out for each of the users. Take it out"
    if found.is_key and found.source[0] == "headers":
        # It can't be allowed by name. Whoever wrote the file has to say that it is no key, and the
        # calls of the owner still need it: a document could go to another project without it.
        return (
            f"{said}. If it lets nobody in, such as the id of a project, move it from "
            f"{shown(*found.source)} into the headers of upload, remove and set_call"
        )
    if found.is_key or not allow_in:
        return said
    return f"{said}. If everyone may send it, add {_name(sent)} to {allow_in}"


def _name(sent: Sent) -> str:
    """What allows it. A name can be the login itself, so that one is not repeated."""
    return "that name" if sent.kind == "name" else shown(sent.field)


def _where(sent: Sent) -> str:
    return f"a name in {shown(*sent.place)}" if sent.kind == "name" else shown(*sent.place)


def shown(*names: int | str) -> str:
    """Where in the app file something is, for a message.

    A header without a space after its colon is read as one long name, with the login in it. So a
    name is only shown when it is one word and does not look like a key.
    """
    return (
        ".".join(
            str(name)
            if re.fullmatch(r"[\w.-]{1,60}", str(name)) and not looks_random(str(name))
            else "(a name that is not one word)"
            for name in names
        )
        or "the file"
    )


# What somebody is known by


def _known(spec: AppSpec) -> Iterator[Known]:
    """Every value in ``headers``, ``url`` and ``logins`` that can say who somebody is."""
    own: list[tuple[tuple[str, ...], str, str]] = [
        (("headers", name), part, text)
        for name, value in spec.headers.items()
        if not spec.goes_out_for_all(name)
        for part, text in _parts(name, value)
    ]
    own += [(("url",), "password", text) for text in _url_login(spec.url)]
    theirs = [
        [
            (part, text)
            for name, value in login.items()
            if name.lower() not in HARMLESS or name.lower().startswith("x-tenant")
            for part, text in _parts(name, value)
        ]
        for login in spec.logins.values()
    ]
    # What each of the users sends anyway tells nobody apart. A guest sends nothing. When all of the
    # others send it, it is no key of the owner alone, but it can still tell them from the guest.
    each = [{text.casefold() for _, text in parts} for parts in theirs]
    common = set.intersection(*each) if each else set()
    members = [texts for texts in each if texts]
    of_members = set.intersection(*members) if len(members) > 1 else set()
    for source, part, text in own:
        login = is_login_name(part)
        is_key = _is_key(source[-1], part, text) and text.casefold() not in of_members
        if text.casefold() not in common:
            named = (*source, part) if source[-1].lower() == "cookie" != part.lower() else source
            yield Known(text.casefold(), named, is_key, _is_seen_inside(login, text))
    for parts in theirs:
        for part, text in parts:
            if text.casefold() not in common:
                # It can be public, as the key that an app gives to guests. So it is never a key that
                # the app file cannot allow by name.
                inside = _is_seen_inside(is_login_name(part), text)
                yield Known(text.casefold(), ("logins",), False, inside)


def _is_key(header: str, part: str, text: str) -> bool:
    """Whether a value of the owner lets somebody in, and does not only name or describe them."""
    shared = _is_shared_by_many(part)
    if looks_random(text):
        return not (shared and (_UUID.fullmatch(text) or _AN_ID.search(part)))
    if shared or PLAIN_WORD.fullmatch(text) or _ADDRESS.fullmatch(text):
        return False
    if is_login_name(part):
        return len(text) >= SHORTEST
    # A cookie can hold a login under any name: "sess", "remember_me", "PHPSESSID".
    if header.lower() != "cookie" or len(text) < LONG:
        return False
    # "help-desk" is no key, unless it is the whole session.
    return not PLAIN_WORDS.fullmatch(text) or any(map(_SESSION.fullmatch, _words(part)))


def _words(name: str) -> list[str]:
    """The words in a name: "X-Project-Id" and "projectId" have the same."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name).lower()
    # What a proxy that did the login says about somebody, such as "X-Auth-Request-Groups".
    words = re.sub(r"^x-auth-(?:request-|user-)?", "", words)
    return re.split(r"[^a-z]+", words)


def _is_shared_by_many(name: str) -> bool:
    """Whether a name says "group" or "org", and nothing about a login."""
    parts = _words(name)
    shared = any(_SHARED.fullmatch(part.removesuffix("s")) for part in parts)
    return shared and not any(_SESSION.fullmatch(part) or is_login_name(part) for part in parts)


def _is_seen_inside(login: bool, text: str) -> bool:
    """Whether a value means the same inside a longer text. "customer support" does not."""
    plain = PLAIN_WORD if login else PLAIN_WORDS
    return len(text) >= SHORTEST and not plain.fullmatch(text)


def _parts(name: str, value: str) -> Iterator[tuple[str, str]]:
    """A header as it is, and each part that can stand on its own, with the name of the part."""
    value = value.strip()
    if value:
        yield name, value
    if with_scheme := _SCHEME.fullmatch(value):
        scheme, value = with_scheme.groups()
        yield name, value
        if scheme.lower() == "basic":
            try:
                pair = base64.b64decode(value + "=" * (-len(value) % 4)).decode()
            except ValueError:
                return
            yield from (("password", text) for text in _pair(pair))
            return
    elif is_login_name(name) and (with_scheme := _ANY_SCHEME.fullmatch(value)):
        yield name, with_scheme.group(2)
    lists = _cookies(value) if name.lower() == "cookie" else {name: value}
    for of, items in lists.items():
        # In a list of groups, plain words are no keys.
        in_cookie = name.lower() == "cookie"
        for item in filter(None, map(str.strip, items.split(",") if "," in items else ())):
            yield "" if PLAIN_WORDS.fullmatch(item) and not in_cookie else of, item
    for piece in re.split(r"[;,\s]+", value):
        named = re.fullmatch(r"([\w.-]+)([=:])(.+)", piece)
        if named and (text := named.group(3).strip('"=')):
            yield named.group(1), text
            if unquote(text) != text:
                yield named.group(1), unquote(text)


def _pair(pair: str) -> Iterator[str]:
    """What is secret in "name:password". Without a password, the name is the key."""
    name, _, password = pair.partition(":")
    yield from (pair, password) if password else (name,) if name else ()


def _address(url: str) -> tuple[str, str]:
    """The login in an address, and all that comes after it."""
    rest = url.partition("://")[2] or url
    end = min((at for mark in "/?#" if (at := rest.find(mark)) >= 0), default=len(rest))
    login, _, host = rest[:end].rpartition("@")
    return login, host + rest[end:]


def _url_login(url: str) -> Iterator[str]:
    login = unquote(_address(url)[0])
    if login:
        yield base64.b64encode(login.encode()).decode()
        yield from _pair(login)


# What goes out for each of the users


def _all_sent(spec: AppSpec) -> Iterator[Sent]:
    yield from _in_address(("url",), _address(spec.url)[1])
    for what, call in _calls(spec):
        yield from _in_address((what, "path"), call.path)
        yield from _in_data((what, "body"), "body", call.body)


def _in_address(place: tuple[str, ...], address: str) -> Iterator[Sent]:
    path, _, query = address.partition("?")
    yield Sent(place, place[-1], path, "all")  # a key can hold a slash
    for step in path.split("/"):
        yield Sent(place, place[-1], unquote(step), "step")
    for name, value in parse_qsl(query, keep_blank_values=True):
        yield Sent(place, name, name, "name")
        yield Sent((*place, name), name, value, "value")
    # A plus goes out as it is, and not every app reads it as a space.
    for name, value in parse_qsl(query.replace("+", "%2B")) if "+" in query else ():
        yield Sent((*place, name), name, value, "value")


def _in_data(place: tuple[str, ...], field: str, data: Any) -> Iterator[Sent]:
    if isinstance(data, dict):
        for name, item in data.items():
            yield Sent(place, str(name), str(name), "name")
            yield from _in_data((*place, str(name)), str(name), item)
    elif isinstance(data, list | tuple):
        for item in data:
            yield from _in_data(place, field, item)
    elif isinstance(data, str):
        yield Sent(place, field, data, "value")
        if data.lstrip().startswith(("{", "[")):
            try:
                inner = json.loads(data)
            except ValueError:
                return
            yield from _in_data(place, field, inner)
    elif isinstance(data, int | float) and not isinstance(data, bool):
        yield Sent(place, field, str(data), "number")


def _holds(sent: Sent, known: Known) -> bool:
    """Whether a value that is sent is one that somebody is known by, or has it inside."""
    value, chance = known.value, SHORTEST if sent.kind != "number" else LONG
    if len(value) < chance and not _says_who(sent):
        return False
    texts = {
        text.casefold()
        for text in (sent.text, unquote_plus(sent.text), re.sub(r"\\(.)", r"\1", sent.text))
    }
    if value in texts:
        return True
    pattern = rf"(?<![^\W_]){re.escape(value)}(?![^\W_])"
    return known.inside and any(re.search(pattern, text) for text in texts)


def _says_who(sent: Sent) -> bool:
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", sent.field)
    return sent.kind in {"value", "number"} and (
        is_login_name(sent.field) or any(map(_WHO.fullmatch, re.split(r"[^A-Za-z]+", words)))
    )


# A login that is nowhere else in the app file


def _may_be_login(sent: Sent) -> bool:
    """Whether a fixed value can be somebody's login, by its name or by its looks."""
    if sent.kind == "all":
        return False
    if _has_random(sent.text) and sent.field.lower() not in _PUBLIC_NAMES:
        return sent.kind != "number" or len(sent.text) >= LONG
    if sent.kind in {"name", "step"} or not is_login_name(sent.field) or is_filled_in(sent.text):
        return False
    if sent.kind == "number":
        return len(sent.text) >= LONG  # a small one is a limit or a count
    return len(sent.text) >= SHORTEST and not PLAIN_WORD.fullmatch(sent.text)


def is_filled_in(value: str) -> bool:
    """Whether a value is filled in for each user, with no more beside it than "lang=en"."""
    parts = [part.strip() for part in re.split("[;,]", value) if part.strip()]
    fixed = [part for part in parts if not _FILLED_IN.fullmatch(part)]
    settings = [found for part in fixed if (found := _SETTING.fullmatch(part))]
    if len(fixed) == len(parts) or len(settings) < len(fixed) or _has_random(value):
        return False
    return not any(is_login_name(found.group(1)) for found in settings)


def _has_random(value: str) -> bool:
    return any(map(looks_random, PLACEHOLDER.split(value)))
