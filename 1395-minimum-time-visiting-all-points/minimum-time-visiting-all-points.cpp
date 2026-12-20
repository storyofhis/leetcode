class Solution {
    // points = [[1,1],[3,4],[-1,0]]
public:
    int minTimeToVisitAllPoints(vector<vector<int>>& points) {
        int ans = 0;
        // [-1, 0]
        int x1 = points.back()[0]; // -1
        int y1 = points.back()[1]; // 0
        points.pop_back();
        while (!points.empty()) {
            // [3,4], [1,1]
            int x2 = points.back()[0]; // 3 1
            int y2 = points.back()[1]; // 4 1
            points.pop_back();
    
            ans += max(abs(y2 - y1), abs(x2 - x1)); // max(abs(4-0), abs(3-(-1))) = 4, 4 + max(3, 2) = 7
            x1 = x2; // 3
            y1 = y2; // 4
        }

        return ans;
    }
};