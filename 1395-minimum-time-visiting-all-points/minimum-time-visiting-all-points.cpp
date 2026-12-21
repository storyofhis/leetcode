class Solution {
    // points = [[1,1],[3,4],[-1,0]]
public:
    int minTimeToVisitAllPoints(vector<vector<int>>& points) {
        int ans = 0;
        int x1 = points.back()[0];
        int y1 = points.back()[1];
        points.pop_back();
        
        while (!points.empty()) {
            int x2 = points.back()[0];
            int y2 = points.back()[1];
            points.pop_back();

            ans += max(abs(y2-y1), abs(x2-x1));

            x1 = x2;
            y1 = y2;
        }


        return ans;
    }
};