
"""
Экзаменационное задание: Оптимизация маршрутов (Вариант 1).

Реализация на Python:
- чтение входных данных из input.txt;
- поиск оптимальных маршрутов по длине, времени и стоимости (алгоритм Дейкстры);
- выбор компромиссного маршрута на основе заданных приоритетов;
- вывод результата в output.txt.

Автор: <ТВОЁ ИМЯ>
Преподаватель: Анна Царина
Дисциплина: Алгоритмы и структуры данных
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappush, heappop
from math import inf
from pathlib import Path
from typing import Dict, List, Tuple, Optional


CityId = int
MetricTuple = Tuple[int, int, int]  # (длина, время, стоимость)


@dataclass
class Edge:
    to: CityId
    length: int
    time: int
    cost: int


@dataclass
class Route:
    criterion: str
    path: List[CityId]
    totals: MetricTuple


CRITERION_LABELS = {
    "Д": "ДЛИНА",
    "В": "ВРЕМЯ",
    "С": "СТОИМОСТЬ",
}

METRIC_INDEX = {
    "Д": 0,
    "В": 1,
    "С": 2,
}


def parse_input(path: Path):
    text = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    section = None
    city_id_to_name: Dict[CityId, str] = {}
    city_name_to_id: Dict[str, CityId] = {}
    graph: Dict[CityId, List[Edge]] = {}
    requests: List[Tuple[str, str, List[str]]] = []

    for line in lines:
        if line == "[CITIES]":
            section = "CITIES"
            continue
        if line == "[ROADS]":
            section = "ROADS"
            continue
        if line == "[REQUESTS]":
            section = "REQUESTS"
            continue

        if section == "CITIES":
            id_part, name_part = line.split(":", 1)
            city_id = int(id_part.strip())
            name = name_part.strip()
            city_id_to_name[city_id] = name
            city_name_to_id[name] = city_id
            graph.setdefault(city_id, [])

        elif section == "ROADS":
            left, right = line.split(":", 1)
            left = left.strip()
            right = right.strip()

            left = left.replace(" ", "")
            id1_str, id2_str = left.split("-")
            id1 = int(id1_str)
            id2 = int(id2_str)

            parts = [p.strip() for p in right.split(",")]
            length = int(parts[0])
            time = int(parts[1])
            cost = int(parts[2])

            graph.setdefault(id1, []).append(Edge(id2, length, time, cost))
            graph.setdefault(id2, []).append(Edge(id1, length, time, cost))

        elif section == "REQUESTS":
            route_part, priority_part = line.split("|", 1)
            route_part = route_part.strip()
            priority_part = priority_part.strip()

            from_name, to_name = [p.strip() for p in route_part.split("->", 1)]

            if priority_part.startswith("(") and priority_part.endswith(")"):
                inside = priority_part[1:-1]
            else:
                inside = priority_part
            priorities = [p.strip() for p in inside.split(",") if p.strip()]

            requests.append((from_name, to_name, priorities))

    return city_id_to_name, city_name_to_id, graph, requests


def dijkstra(
    graph: Dict[CityId, List[Edge]],
    start: CityId,
    end: CityId,
    metric_index: int,
) -> Optional[Dict[CityId, Tuple[Optional[CityId], int, int, int]]]:
    dist: Dict[CityId, float] = {}
    parent: Dict[CityId, Tuple[Optional[CityId], int, int, int]] = {}

    for v in graph.keys():
        dist[v] = inf
    dist[start] = 0.0
    parent[start] = (None, 0, 0, 0)

    heap: List[Tuple[float, CityId]] = []
    heappush(heap, (0.0, start))

    while heap:
        cur_dist, u = heappop(heap)
        if cur_dist > dist[u]:
            continue
        if u == end:
            break

        for edge in graph[u]:
            v = edge.to
            metrics = (edge.length, edge.time, edge.cost)
            weight = metrics[metric_index]
            new_dist = cur_dist + weight
            if new_dist < dist[v]:
                dist[v] = new_dist
                parent[v] = (u, edge.length, edge.time, edge.cost)
                heappush(heap, (new_dist, v))

    if dist[end] == inf:
        return None
    return parent


def restore_route(
    parent: Dict[CityId, Tuple[Optional[CityId], int, int, int]],
    start: CityId,
    end: CityId,
    criterion_letter: str,
) -> Route:
    if start == end:
        return Route(
            criterion=criterion_letter,
            path=[start],
            totals=(0, 0, 0),
        )

    path: List[CityId] = []
    total_length = 0
    total_time = 0
    total_cost = 0

    cur = end
    while cur is not None and cur != start:
        path.append(cur)
        prev, length, time, cost = parent[cur]
        if prev is None:
            break
        total_length += length
        total_time += time
        total_cost += cost
        cur = prev

    path.append(start)
    path.reverse()

    return Route(
        criterion=criterion_letter,
        path=path,
        totals=(total_length, total_time, total_cost),
    )


def choose_compromise(
    routes: List[Route],
    priorities: List[str],
) -> Optional[Route]:
    existing_routes = [r for r in routes if r.path]

    if not existing_routes:
        return None

    best_route: Optional[Route] = None
    best_key: Optional[Tuple[int, int, int]] = None

    for r in existing_routes:
        d, t, c = r.totals
        metrics = (d, t, c)

        key = tuple(metrics[METRIC_INDEX[p]] for p in priorities)

        if best_key is None or key < best_key:
            best_key = key
            best_route = r

    return best_route


def format_route(
    route: Route,
    city_id_to_name: Dict[CityId, str],
) -> str:
    d, t, c = route.totals
    cities_str = " -> ".join(city_id_to_name[cid] for cid in route.path)
    label = CRITERION_LABELS[route.criterion]
    return f"{label}: {cities_str} | Д={d}, В={t}, С={c}"


def main():
    input_path = Path("input.txt")
    output_path = Path("output.txt")

    if not input_path.exists():
        raise FileNotFoundError("Файл input.txt не найден в текущей директории.")

    city_id_to_name, city_name_to_id, graph, requests = parse_input(input_path)

    output_lines: List[str] = []

    for from_name, to_name, priorities in requests:
        if from_name not in city_name_to_id or to_name not in city_name_to_id:
            output_lines.append(
                f"ОШИБКА: город(а) '{from_name}' или '{to_name}' не найдены."
            )
            output_lines.append("")
            continue

        start = city_name_to_id[from_name]
        end = city_name_to_id[to_name]

        routes: List[Route] = []

        for crit_letter, metric_idx in (("Д", 0), ("В", 1), ("С", 2)):
            parent = dijkstra(graph, start, end, metric_idx)
            if parent is None:
                routes.append(
                    Route(
                        criterion=crit_letter,
                        path=[],
                        totals=(0, 0, 0),
                    )
                )
            else:
                routes.append(restore_route(parent, start, end, crit_letter))

        for r in routes:
            if not r.path:
                label = CRITERION_LABELS[r.criterion]
                output_lines.append(f"{label}: маршрут не найден")
            else:
                output_lines.append(format_route(r, city_id_to_name))

        compromise_route = choose_compromise(routes, priorities)
        if compromise_route is None or not compromise_route.path:
            output_lines.append("КОМПРОМИСС: маршрут не найден")
        else:
            d, t, c = compromise_route.totals
            cities_str = " -> ".join(city_id_to_name[cid] for cid in compromise_route.path)
            output_lines.append(
                f"КОМПРОМИСС: {cities_str} | Д={d}, В={t}, С={c}"
            )

        output_lines.append("")

    output_text = "\n".join(output_lines).rstrip() + "\n"
    output_path.write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()
