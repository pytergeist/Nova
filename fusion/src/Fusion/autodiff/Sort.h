#ifndef SORT_H
#define SORT_H

#include <queue>
#include <vector>

#include "AutodiffMeta.h"

template <typename T> class Sort {
 public:
   Sort(std::size_t numNodes) : numNodes_(numNodes) {};

   std::vector<std::size_t>
   calc_indegree(std::vector<INode<T>> &nodes,
                 std::vector<ProducerInfo> &produced_by) {
      // This belongs in the graph??? not in the sort - also iteratively update
      // this do not calculate on method exe
      std::vector<size_t> inDegree(numNodes_);
      for (size_t i = 0; i < numNodes_; i++) {
         size_t increment = 0;
         auto inp = nodes.at(i).inputs();
         // inspect O(?) for this impl
         for (size_t j = 0; j < inp.size(); j++) {
            if (produced_by.at(inp.at(j).idx).nid.is_valid()) {
               increment++;
            }
            inDegree.at(i) = increment;
         }
      };
      return inDegree;
   };

   std::vector<NodeID>
   topological_sort(std::vector<INode<T>> &nodes,
                    std::vector<ProducerInfo> &produced_by,
                    std::vector<std::vector<ConsumerInfo>> &consumed_by,
                    std::vector<NodeID> &node_ids) {
      std::queue<NodeID> q;
      std::vector<size_t> in_degree = calc_indegree(nodes, produced_by);
      for (size_t i = 0; i < numNodes_; i++) {
         if (i > in_degree.size()) {
            throw std::runtime_error(
                "Number of nodes greater than indegree vec");
         };
         if (in_degree.at(i) == 0) {
            q.push(node_ids.at(i));
         }
      }
      std::vector<NodeID> result;
      while (!q.empty()) {
         const NodeID nid = q.front();
         q.pop();
         result.push_back(nid);
         auto outputs = nodes.at(nid.idx).outputs();
         for (std::size_t j = 0; j < outputs.size(); ++j) {
            const std::vector<ConsumerInfo> &children =
                consumed_by.at(outputs.at(j).idx);
            for (auto k : children) {
               --in_degree.at(k.nid.idx);
               if (in_degree.at(k.nid.idx) == 0) {
                  q.push(k.nid);
               }
            }
         }
      }
      if (result.size() != numNodes_) {
         throw std::runtime_error("Number of nodes greater than indegree vec - "
                                  "graph contains cycles!");
      }

      return result;
   }

 private:
   std::vector<NodeID> sorted;
   std::size_t numNodes_;
};

#endif // SORT_H
