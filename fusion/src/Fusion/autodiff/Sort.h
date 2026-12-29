#ifndef SORT_H
#define SORT_H

#include <cstddef>
#include <queue>
#include <stdexcept>
#include <vector>

#include "Graph.h"

template <typename T>
class Sort {
public:
    static std::vector<NodeID>
    topological_sort(const Graph<T> &graph) {
        IDTable<NodeID, std::size_t> in_degree = calc_indegree(graph);

        std::queue<NodeID> q;
        std::vector<NodeID> result;

        result.reserve(graph.node_ids().size());

        for (const NodeID nid : graph.node_ids()) {
            if (in_degree.at(nid) == 0) {
                q.push(nid);
            }
        }

        while (!q.empty()) {
            const NodeID nid = q.front();
            q.pop();

            result.push_back(nid);

            const INode<T> &node = graph.get_node(nid);

            for (const ValueID vid : node.outputs()) {
                const std::vector<ConsumerInfo>& children = graph.get_consumed_by(vid);

                for (const ConsumerInfo &child : children) {
                    std::size_t &degree = in_degree.at(child.nid);

                    if (degree == 0) {
                        throw std::logic_error(
                            "Invalid graph: in-degree underflow");
                    }

                    if (--degree == 0) {
                        q.push(child.nid);
                    }
                }
            }
        }

        if (result.size() != graph.node_ids().size()) {
            throw std::runtime_error(
                "Topological sort failed: cyclic or inconsistent graph");
        }

        return result;
    }

private:
    static IDTable<NodeID, std::size_t>
    calc_indegree(const Graph<T> &graph) {
        IDTable<NodeID, std::size_t> in_degree;
        in_degree.resize(graph.node_count());

        for (const NodeID nid : graph.node_ids()) {
            const INode<T> &node = graph.get_node(nid);

            for (const ValueID vid : node.inputs()) {
                if (graph.get_produced_by(vid).nid.is_valid()) {
                    ++in_degree.at(nid);
                }
            }
        }

        return in_degree;
    }
};

#endif // SORT_H